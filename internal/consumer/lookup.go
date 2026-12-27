package consumer

import "slices"

// lookupMin is the fewest tokens that must have stood before for a head to guess from them where its engine makes no
// guesses, and lookupSure the fewest for it to guess before its engine does; Config.LookupMin and LookupSure name
// others. By Flash-Next on an RTX PRO 6000 and Qwen4-35B-A3B on an M1 Pro (docs/LEFT-OUT.md, Drafts by lookup): after
// a run of 16 a text is being copied, as an edited function copies its prompt, and 96 to 100% of the guesses were
// right; with a run of 6 before the head a third of them were right in JSON, where nine in ten of the MTP head's are,
// and JSON lost 6% and 10%. Where no head guesses, a short run's guesses cost their rows and nothing else. Runs under
// 6 were not run on a model.
const (
	lookupMin  = 6
	lookupSure = 16
)

// lookupCap is the longest run of tokens lookup compares: a longer one says no more about what follows.
const lookupCap = 32

// lookup guesses the tokens that follow toks, a session's tokens so far, by what followed them before: the n tokens
// behind the latest earlier place where the last tokens of toks stood, for the longest such run, of least tokens or
// more. Without one it returns nothing. An answer that repeats its prompt, as an edited function does, is guessed
// right for as long as it repeats, and the engine runs nothing for the guesses. Where that place is fewer than n tokens
// back, the text repeats every so many tokens, a table's rule or a list of zeros, and the guesses go on repeating so.
// ponytail: every earlier token is looked at for every guess, 65,536 of them in 35 µs, and in 1 ms where nearly all
// are one token, each then the end of a run that is compared; an index of each token's places when contexts of
// hundreds of thousands show in a step's time.
func lookup(toks []int32, least, n int) []int32 {
	last := len(toks) - 1
	best, at := 0, 0
	for i := last - 1; i >= 0 && best < lookupCap; i-- {
		k := 0
		for k < lookupCap && k <= i && toks[i-k] == toks[last-k] {
			k++
		}
		if k > best {
			best, at = k, i
		}
	}
	if best == 0 || best < least {
		return nil
	}
	g := toks[at+1 : min(at+1+n, len(toks))]
	if p := last - at; len(g) < n { // the tokens end p behind that place
		g = slices.Clone(g)
		for len(g) < n {
			g = append(g, g[len(g)-p])
		}
	}
	return g
}
