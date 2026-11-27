package bridge

import (
	"context"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// serverAPI is the Bridge service a server connection sees: the pull service plus sessions, administration, and the
// routed experts' reports and steering.
type serverAPI struct{ pullAPI }

// Run starts a session.
func (a *serverAPI) Run(args wire.RunArgs, r *wire.RunReply) (err error) {
	*r, err = a.b.start(a.ctx, a.connID, args)
	return err
}

// Next long-polls a session for its tokens.
func (a *serverAPI) Next(args wire.NextArgs, r *wire.NextReply) (err error) {
	*r, err = a.b.next(a.ctx, a.connID, args)
	return err
}

// Free ends a session of this connection; an unknown one is no error.
func (a *serverAPI) Free(session uint64, _ *wire.Empty) error {
	if r := a.b.sessions.get(session); r != nil && r.owner == a.connID {
		a.b.free(session)
	}
	return nil
}

// Keep ends the run of a session of this connection and keeps its state on its consumers, for a Run that continues it.
func (a *serverAPI) Keep(session uint64, r *wire.KeepReply) (err error) {
	*r, err = a.b.keep(a.ctx, a.connID, session)
	return err
}

// Requests lists the pending connection requests.
func (a *serverAPI) Requests(_ wire.Empty, r *[]wire.ConnRequest) error {
	*r = a.b.requests.list()
	return nil
}

// Approve admits a pending request's key.
func (a *serverAPI) Approve(args wire.ApproveArgs, _ *wire.Empty) error {
	return a.b.requests.approve(args.ID, args.Comment, a.b.cfg.Authorized)
}

// Deny refuses a pending request's key for a while.
func (a *serverAPI) Deny(args wire.DenyArgs, _ *wire.Empty) error {
	return a.b.requests.deny(args.ID)
}

// MoE reports the routed experts of the consumers of a model ("": the only hosted one).
func (a *serverAPI) MoE(model string, r *wire.MoEReply) (err error) {
	*r, err = a.b.moe(a.ctx, model)
	return err
}

// Steer steers the routers of one of the bridge's own consumers.
func (a *serverAPI) Steer(args wire.SteerArgs, r *wire.ConsumerMoE) (err error) {
	*r, err = a.b.steer(a.ctx, args)
	return err
}

// Events long-polls for events after args.After.
func (a *serverAPI) Events(args wire.EventsArgs, r *wire.EventsReply) error {
	*r = a.b.events.wait(a.ctx, args)
	return nil
}

// pullAPI is the Bridge service a pull connection sees: the composition and the download relay only. ctx ends with
// the connection.
type pullAPI struct {
	b      *Bridge
	peer   auth.Peer
	connID uint64
	ctx    context.Context
}

// Composition reports everything the bridge knows of the network.
func (a *pullAPI) Composition(_ wire.Empty, r *wire.Composition) error {
	*r = a.b.Composition()
	return nil
}

// Manifest opens a chunk download.
func (a *pullAPI) Manifest(args wire.ManifestArgs, r *wire.ManifestReply) (err error) {
	*r, err = a.b.downloads.manifest(a.ctx, a.connID, a.peer, args)
	return err
}

// Read reads a piece of a download's file.
func (a *pullAPI) Read(args wire.DownloadRead, r *wire.ReadReply) (err error) {
	*r, err = a.b.downloads.read(a.ctx, a.connID, args)
	return err
}

// Done ends a download.
func (a *pullAPI) Done(args wire.DoneArgs, _ *wire.Empty) error {
	return a.b.downloads.done(a.connID, args)
}
