package bridge

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log"
	"slices"
	"sync"
	"time"

	"splitmeshai/internal/wire"
)

// moeTimeout is how long a consumer may take to answer about its routed experts. It answers between two passes, so
// behind the one under way: a long prompt can take longer, and its answer then comes too late to be heard.
const moeTimeout = 5 * time.Second

// routed lists the consumers of a model that host layers with routed experts, in layer order: none for a dense model,
// or while only consumers that do not say (Info.Experts) are connected.
func (r *registry) routed(model string) (string, []*node, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	g, err := r.resolve(model)
	if err != nil {
		return "", nil, err
	}
	var out []*node
	for _, ns := range g.ranges {
		for _, n := range ns {
			if !n.info.Seed && n.info.Experts > 0 {
				out = append(out, n)
			}
		}
	}
	slices.SortFunc(out, func(a, b *node) int {
		return cmp.Or(cmp.Compare(a.info.Layers.Layer0, b.info.Layers.Layer0), cmp.Compare(a.info.Layers.Layer1, b.info.Layers.Layer1), cmp.Compare(a.id, b.id))
	})
	return g.id, out, nil
}

// ask calls one of the bridge's own consumers about its routed experts (m: a MoECall or a Steer) and returns its
// report. A consumer's own refusal comes back as a wire.RemoteError; any other error says no more than that there was
// no usable answer, since a transport's error names addresses.
func ask(ctx context.Context, n *node, m *wire.Msg) (*wire.MoE, error) {
	ctx, cancel := context.WithTimeout(ctx, moeTimeout)
	defer cancel()
	r, err := n.conn.Call(ctx, m)
	var refused wire.RemoteError
	layers := n.info.Layers.Layer1 - n.info.Layers.Layer0
	switch {
	case errors.As(err, &refused):
		return nil, refused
	case err != nil:
		return nil, fmt.Errorf("no answer within %v", moeTimeout)
	case r.Stats == nil || !r.Stats.Sane(layers, n.info.Experts):
		return nil, errors.New("an answer that is no report of its experts")
	}
	return r.Stats, nil
}

// moe is Bridge.MoE: the reports of the model's consumers with routed experts. The bridge's own are asked, all at
// once; one attached to a peer bridge is listed with that bridge's name, which is where to ask.
func (b *Bridge) moe(ctx context.Context, model string) (wire.MoEReply, error) {
	id, nodes, err := b.registry.routed(model)
	if err != nil {
		return wire.MoEReply{}, err
	}
	rep := wire.MoEReply{Model: id, Consumers: make([]wire.ConsumerMoE, len(nodes))}
	var wg sync.WaitGroup
	for i, n := range nodes {
		c := &rep.Consumers[i]
		*c = wire.ConsumerMoE{ID: n.id, Host: n.info.Host, Layers: n.info.Layers}
		if n.peer != nil {
			c.Bridge = n.peer.fp
			continue
		}
		wg.Go(func() {
			var err error
			if c.MoE, err = ask(ctx, n, &wire.Msg{MoE: &wire.MoECall{}}); err != nil { // a message of its own: Call numbers it
				c.Err = err.Error()
			}
		})
	}
	wg.Wait()
	return rep, nil
}

// steer is Bridge.Steer: it replaces the steering of one of the bridge's own consumers and returns the consumer's
// report after it. What the caller got wrong, and what the consumer refuses, is an ErrSteer. A consumer that does not
// answer in time may still take the steering once its pass is through.
func (b *Bridge) steer(ctx context.Context, a wire.SteerArgs) (wire.ConsumerMoE, error) {
	bad := func(format string, args ...any) (wire.ConsumerMoE, error) {
		return wire.ConsumerMoE{}, fmt.Errorf(wire.ErrSteer+": "+format, args...)
	}
	n := b.registry.get(a.Consumer)
	switch {
	case n == nil:
		return bad("no consumer %q", a.Consumer)
	case n.peer != nil:
		return bad("consumer %s is attached to the bridge %s: steer it through that one", n.id, n.peer.fp)
	case n.info.Seed || n.info.Experts == 0:
		return bad("consumer %s hosts no routed experts", n.id)
	}
	if err := a.Steer.Check(n.info.Layers, n.info.Experts); err != nil {
		return bad("%v", err)
	}
	m, err := ask(ctx, n, &wire.Msg{Steer: &a.Steer})
	var refused wire.RemoteError
	switch {
	case errors.As(err, &refused):
		return bad("consumer %s: %s", n.id, string(refused))
	case err != nil:
		return wire.ConsumerMoE{}, fmt.Errorf("consumer %s: %v; the steering may still apply once its pass is through", n.id, err)
	}
	log.Printf("consumer %s (%s, layers %s) steered: bias %g, %d offsets", n.id, n.info.Host, n.info.Layers, a.Bias, len(a.Offsets))
	return wire.ConsumerMoE{ID: n.id, Host: n.info.Host, Layers: n.info.Layers, MoE: m}, nil
}
