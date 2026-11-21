package mesh

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdh"
	"crypto/hkdf"
	"crypto/sha256"
	"errors"
)

// tagLen is the length of the tag that starts every sealed datagram and names its link and direction.
const tagLen = 8

// maxData is how many data datagrams one link seals before it stops carrying messages, which then take the relay.
// ponytail: AES-GCM with random nonces is good for 2^32 datagrams under one key, and data is at least half of what a
// link seals; at 3000 datagrams a second that is four days of a link's every session decoding flat out. The keys
// last as long as the two processes: restart a consumer to renew them, or add a rekey when links must outlive this.
const maxData = 1 << 30

// keys are one link's secrets: an AEAD and a tag for each direction. They come from the X25519 secret of the two
// consumers' keys, so the bridges that passed the public keys on can neither read nor forge a datagram.
type keys struct {
	out, in       cipher.AEAD
	tagOut, tagIn [tagLen]byte
}

func deriveKeys(priv *ecdh.PrivateKey, peer []byte) (*keys, error) {
	pub, err := ecdh.X25519().NewPublicKey(peer)
	if err != nil {
		return nil, err
	}
	secret, err := priv.ECDH(pub)
	if err != nil {
		return nil, err
	}
	lo, hi := priv.PublicKey().Bytes(), peer
	c := bytes.Compare(lo, hi)
	switch {
	case c == 0:
		return nil, errors.New("mesh: a link to this node's own key")
	case c > 0:
		lo, hi = hi, lo
	}
	okm, err := hkdf.Key(sha256.New, secret, append(bytes.Clone(lo), hi...), "splitmesh link 1", 2*32+2*tagLen)
	if err != nil {
		return nil, err
	}
	out, in := 0, 1 // the lower key sends with the first key and tag, the higher with the second
	if c > 0 {
		out, in = 1, 0
	}
	k := &keys{}
	if k.out, err = aead(okm[32*out : 32*out+32]); err != nil {
		return nil, err
	}
	if k.in, err = aead(okm[32*in : 32*in+32]); err != nil {
		return nil, err
	}
	copy(k.tagOut[:], okm[64+tagLen*out:])
	copy(k.tagIn[:], okm[64+tagLen*in:])
	return k, nil
}

func aead(key []byte) (cipher.AEAD, error) {
	b, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCMWithRandomNonce(b)
}
