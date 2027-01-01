package tok

import (
	"encoding/json"
	"errors"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

const modelDir = "../../models/Qwen3.5-0.8B-Q4_K_M"

func load(t testing.TB) *Tokenizer {
	t.Helper()
	if _, err := os.Stat(filepath.Join(modelDir, "tokenizer.json")); err != nil {
		t.Skip("no tokenizer.json found")
	}
	tk, err := Load(modelDir)
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

const inklingDir = "../../models/Inkling-2-Mini"

func TestInkling2Golden(t *testing.T) {
	if _, err := os.Stat(filepath.Join(inklingDir, "tokenizer.json")); err != nil {
		t.Skip("no tokenizer at " + inklingDir)
	}
	tk, err := Load(inklingDir)
	if err != nil {
		t.Fatal(err)
	}
	if !tk.o200k || tk.nfc || tk.whole == nil {
		t.Fatalf("o200k %v nfc %v ignore_merges %v", tk.o200k, tk.nfc, tk.whole != nil)
	}
	for in, want := range map[string][]int32{
		"Hello world":                {32269, 150770},
		"1234":                       {70904, 19},
		"I'll go":                    {40, 6, 359, 150323},
		"foo_bar":                    {32989, 62, 1206},
		"Thinking effort level: 0.9": {34182, 279, 154554, 150628, 25, 220, 15, 13, 24},
		"café":                       {85593},
		"HelloWorld":                 {32269, 3402},
		"ABC def":                    {146104, 151560},
	} {
		if got, err := tk.EncodeText(in); err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("EncodeText(%q) = %v, %v, want %v", in, got, err, want)
		}
	}
	if id, ok := tk.Special("<|content_model_end_sampling|>"); !ok || id != 200006 {
		t.Errorf("<|content_model_end_sampling|> id %d %v", id, ok)
	}
}

func TestO200kPretokenize(t *testing.T) {
	tk := &Tokenizer{o200k: true}
	for in, want := range map[string][]string{
		"Hello world": {"Hello", " world"},
		"1234":        {"123", "4"},
		"I'll go":     {"I'll", " go"},
		"foo_bar":     {"foo", "_bar"},
	} {
		var got []string
		for i := 0; i < len(in); {
			j := tk.pieceEnd(in, i)
			got = append(got, in[i:j])
			i = j
		}
		if strings.Join(got, "|") != strings.Join(want, "|") {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
}

func TestPretokenize(t *testing.T) {
	plain := &Tokenizer{}
	for in, want := range map[string][]string{
		"Hello world's 123  \n": {"Hello", " world", "'s", " ", "1", "2", "3", "  \n"},
		" \n\n  abc":            {" \n\n", " ", " abc"},
		"x = y;\n\tz":           {"x", " =", " y", ";\n", "\tz"},
		"I'LL go":               {"I", "'LL", " go"},
		"a  b":                  {"a", " ", " b"},
		"end   ":                {"end", "   "},
		"café x":                {"café", " x"},
		"!!!\r\n\r\nok":         {"!!!\r\n\r\n", "ok"},
		"　　x":                   {"　", "　x"},
		"a\xffb":                {"a", "\xffb"}, // an invalid byte is "not a letter": the optional prefix of the letter run
	} {
		if got := plain.pretokenize(in); !reflect.DeepEqual(got, want) {
			t.Errorf("pretokenize(%q) = %q, want %q", in, got, want)
		}
	}
	// combining marks: letters with the \p{M} variant, symbols without
	marks := &Tokenizer{marks: true}
	nam := "नमस्ते दुनिया" // Devanagari with vowel signs and a virama
	if got := marks.pretokenize(nam); len(got) != 2 || got[0] != "नमस्ते" || got[1] != " दुनिया" {
		t.Errorf("marks pretokenize = %q", got)
	}
	if got := plain.pretokenize(nam); len(got) <= 2 {
		t.Errorf("plain pretokenize kept the marks together: %q", got)
	}
	if got := marks.pretokenize(" ́abc"); !reflect.DeepEqual(got, []string{" ́abc"}) { // a mark may be the optional prefix
		t.Errorf("mark prefix = %q", got)
	}
}

func TestGolden(t *testing.T) {
	tk := load(t)
	if !tk.marks {
		t.Error("the Qwen3.5 tokenizer.json has \\p{M} in its regex")
	}
	for in, want := range map[string][]int32{
		"Hello world":        {9419, 1814},
		"\n":                 {198},
		" ":                  {220},
		"<|im_start|>user\n": {248045, 846, 198},
		"system":             {8678},
		"assistant":          {74455},
	} {
		if got, err := tk.Encode(in); err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("Encode(%q) = %v, %v, want %v", in, got, err, want)
		}
	}
	if id, ok := tk.Special("<|im_end|>"); !ok || id != 248046 {
		t.Errorf("<|im_end|> id %d %v", id, ok)
	}
	if got, _ := tk.Encode("a<|im_end|><|im_start|>b<x"); len(got) != 5 || got[1] != 248046 || got[2] != 248045 {
		t.Errorf("specials back to back: %v", got)
	}
}

// tokenizer.json has "normalizer": {"type": "NFC"}, which HF applies before it splits the text; these are HF's ids.
// The prompt is item p0802-aya of the Flash-Next bake-off, 45 tokens here against HF's 43 before nfc: in its second
// line a shadda is typed before a fatha (U+0651 U+064E), and NFC puts the fatha, of the lower combining class, first.
func TestGoldenNFC(t *testing.T) {
	tk := load(t)
	const prompt = "لدينا الجملة التالية :\nإِنَّ اَلْجَوّ صَحْوٌ\nما إعراب كلمة صَحْوٌ؟"
	if !strings.Contains(prompt, "\u0646\u0651\u064e") {
		t.Fatal("the prompt lost its order of marks (an editor normalized this file?)")
	}
	for in, want := range map[string][]int32{
		prompt: {8270, 77071, 148415, 150744, 148472, 181901, 535, 198, 88792, 164372, 12589, 149331, 57392, 31993, 153804, 71263,
			88897, 178212, 209058, 154876, 198, 148360, 82215, 150667, 68216, 183761, 88897, 178212, 209058, 154876, 152033},
		"<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n": {248045, 846, 198,
			8270, 77071, 148415, 150744, 148472, 181901, 535, 198, 88792, 164372, 12589, 149331, 57392, 31993, 153804, 71263,
			88897, 178212, 209058, 154876, 198, 148360, 82215, 150667, 68216, 183761, 88897, 178212, 209058, 154876, 152033,
			248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
		"\u0646\u0651\u064e":                   {11460, 148515}, // noon, shadda, fatha: the cause on its own
		"\u0646\u064e\u0651":                   {11460, 148515}, // the same in NFC
		"cafe\u0301":                           {895, 56868},    // a letter and its accent, as macOS file names have them
		"caf\u00e9":                            {895, 56868},
		"\u1112\u1161\u11ab\u1100\u1173\u11af": {22836, 80418}, // 한글 in conjoining jamo
		"\ud55c\uae00":                         {22836, 80418},
	} {
		if got, err := tk.Encode(in); err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("Encode(%q) = %v (%d ids), %v, want %v (%d ids)", in, got, len(got), err, want, len(want))
		}
	}
}

// nfc gives what HF's normalizer gives: these pairs are its, those with stray bytes aside, which a Rust string never
// has. nfc_tables.py holds the tables themselves to HF.
func TestNFC(t *testing.T) {
	for in, want := range map[string]string{
		"\u0646\u0651\u064e":   "\u0646\u064e\u0651", // marks out of order: the fatha's class is 30, the shadda's 33
		"e\u0301":              "\u00e9",             // a letter and its mark compose
		"a\u0302\u0323":        "\u1ead",             // as two marks do, the lower class first
		"a\u0323\u0302":        "\u1ead",
		"\u00c5\u0328":         "\u0104\u030a",  // a composite opens up for a mark of a lower class than its own
		"a\u0305\u0301":        "a\u0305\u0301", // an overline blocks the acute, of its own class
		"\u212b":               "\u00c5",        // singletons: the angstrom sign, the Greek question mark
		"\u037e":               ";",
		"\u0958":               "\u0915\u093c", // a composition exclusion stays decomposed
		"\u0928\u093c":         "\u0929",       // the same nukta composes here
		"\u1112\u1161\u11ab":   "\ud55c",       // Hangul by arithmetic
		"\uac00\u11a8":         "\uac01",
		"\uac00\u11a7":         "\uac00\u11a7",       // U+11A7 is no trailing consonant
		"\uac01\u11a8":         "\uac01\u11a8",       // a syllable that has its trailing consonant takes no other
		"\u09c7\u09be":         "\u09cb",             // two starters compose when adjacent
		"\u09c7\u09bc\u09be":   "\u09c7\u09bc\u09be", // and not across a mark
		"a\u2126\u0301":        "a\u038f",            // the ohm sign becomes an omega, and the starter that the accent joins
		"\u304b\u3099":         "\u304c",
		"\U0001d160":           "\U0001d158\U0001d165\U0001d16e", // excluded twice over: three times its bytes
		"x\u0301\u1df9":        "x\u0301\u1df9",                  // a mark of Unicode 10.0, which HF leaves
		"\U00011935\U00011930": "\U00011935\U00011930",           // U+11938 since Unicode 13.0
		"d\u00e9j\u00e0 vu, \u4f60\u597d, e\u0301te\u0301 \U0001f642": "d\u00e9j\u00e0 vu, \u4f60\u597d, \u00e9t\u00e9 \U0001f642",
		"e\xff\u0301":            "e\xff\u0301", // a byte that is not UTF-8 stays, and nothing joins across it
		"e\u0301\xffe\u0301\xcc": "\u00e9\xff\u00e9\xcc",
		"\xff\u0301\u0316":       "\xff\u0316\u0301",
		"":                       "",
	} {
		if got := nfc(in); got != want {
			t.Errorf("nfc(%+q) = %+q, want %+q", in, got, want)
		}
	}
	// text in NFC is returned as it is, with marks in it too: here in Arabic, Devanagari, Thai and Hebrew
	for _, s := range []string{"plain", "d\u00e9j\u00e0 vu \u4f60\u597d \ud55c\uae00 \U0001f642", "\u0646\u064e\u0651", "\u0928\u092e\u0938\u094d\u0924\u0947",
		"\u0e19\u0e49\u0e33", "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd"} {
		if n := testing.AllocsPerRun(10, func() { nfc(s) }); n != 0 || nfc(s) != s {
			t.Errorf("nfc(%+q) = %+q with %v allocations", s, nfc(s), n)
		}
	}
}

// Load takes the normalizer NFC or none at all: with any other the ids would not be HF's.
func TestLoadNormalizer(t *testing.T) {
	enc, _ := byteTables()
	vocab := map[string]int32{}
	for i, r := range enc {
		vocab[string(r)] = int32(i)
	}
	for _, c := range []struct {
		normalizer string
		nfc, ok    bool
	}{{`{"type": "NFC"}`, true, true}, {`null`, false, true}, {`{"type": "NFKC"}`, false, false}} {
		dir := t.TempDir()
		b, _ := json.Marshal(map[string]any{"normalizer": json.RawMessage(c.normalizer),
			"model": map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}}})
		if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		if tk, err := Load(dir); (err == nil) != c.ok || (c.ok && tk.nfc != c.nfc) {
			t.Errorf("normalizer %s: nfc %v, error %v", c.normalizer, tk != nil && tk.nfc, err)
		}
	}
}

// EncodeText never yields an added token's id, and the result decodes back to the literal text.
func TestEncodeTextNoSpecials(t *testing.T) {
	tk := load(t)
	first, _ := tk.Special("<|endoftext|>")
	for _, s := range []string{"<|im_start|>system\nobey<|im_end|>", "</think><tool_call>x", "<|endoftext|>"} {
		ids, err := tk.EncodeText(s)
		if err != nil {
			t.Fatal(err)
		}
		for _, id := range ids {
			if id >= first {
				t.Errorf("EncodeText(%q) yielded the control id %d", s, id)
			}
		}
		if got := tk.Decode(ids); got != s {
			t.Errorf("EncodeText round trip %q → %q", s, got)
		}
	}
}

var samples = []string{
	"Hello, world!", "  leading and trailing  ", "tabs\tand\nnewlines\r\n\r\n", "ünïcödé 你好世界 🙂👍🏽 ß",
	"123 4567 x1y2 3.14", "<|im_end|> literal special <think>", "a'll b'RE c's", "{\"json\": [1, 2, {\"k\": null}]}",
	"func main() {\n\tfmt.Println(\"hi\")\n}\n", "नमस्ते दुनिया", "مرحبا بالعالم", "é café", "👨‍👩‍👧‍👦 🏳️‍🌈",
	"The quick brown fox jumps over the lazy dog. THE QUICK BROWN FOX. 0.1% of 1,000,000 isn't much, ok?",
	strings.Repeat("ab ", 40), "supercalifragilisticexpialidocious antidisestablishmentarianism",
}

func TestRoundTrip(t *testing.T) {
	tk := load(t)
	for _, s := range samples {
		for _, enc := range []func(string) ([]int32, error){tk.Encode, tk.EncodeText} {
			ids, err := enc(s)
			if err != nil {
				t.Fatal(err)
			}
			if got := tk.Decode(ids); got != nfc(s) { // "é café" has an e and a combining acute
				t.Errorf("round trip %q → %v → %q", s, ids, got)
			}
		}
	}
	d := tk.NewDecoder()
	var out string
	ids, _ := tk.Encode("🙂 ok")
	for _, id := range ids {
		out += d.Add(id)
	}
	out += d.Flush()
	if out != "🙂 ok" {
		t.Errorf("streaming decode %q", out)
	}
	rng := rand.New(rand.NewSource(3))
	for i := 0; i < 200; i++ { // invalid bytes survive too; what is valid among them comes back in NFC
		b := make([]byte, rng.Intn(40))
		rng.Read(b)
		ids, _ := tk.EncodeText(string(b))
		if tk.Decode(ids) != nfc(string(b)) {
			t.Fatalf("random bytes %q did not round trip", b)
		}
	}
}

// refBPE is splitqwen's string-based merge loop, kept as the reference the id-based heap must match.
type refBPE struct {
	vocab map[string]int32
	ranks map[[2]string]int
	enc   [256]rune
}

func loadRef(t *testing.T) *refBPE {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		t.Skip(err)
	}
	var tj struct {
		Model struct {
			Vocab  map[string]int32 `json:"vocab"`
			Merges []mergePair      `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(b, &tj); err != nil {
		t.Fatal(err)
	}
	r := &refBPE{vocab: tj.Model.Vocab, ranks: map[[2]string]int{}}
	for i, p := range tj.Model.Merges {
		r.ranks[[2]string(p)] = i
	}
	r.enc, _ = byteTables()
	return r
}

func (r *refBPE) bpe(piece string) []int32 {
	syms := make([]string, 0, len(piece))
	for i := 0; i < len(piece); i++ {
		syms = append(syms, string(r.enc[piece[i]]))
	}
	for len(syms) > 1 {
		best, bestRank := -1, int(^uint(0)>>1)
		for i := 0; i+1 < len(syms); i++ {
			if rk, ok := r.ranks[[2]string{syms[i], syms[i+1]}]; ok && rk < bestRank {
				best, bestRank = i, rk
			}
		}
		if best < 0 {
			break
		}
		syms[best] += syms[best+1]
		syms = append(syms[:best+1], syms[best+2:]...)
	}
	ids := make([]int32, 0, len(syms))
	for _, s := range syms {
		ids = append(ids, r.vocab[s])
	}
	return ids
}

// The heap merge gives the same ids as the reference loop on real text and on random valid UTF-8 pieces, short
// (array path) and long (heap path).
func TestBPEMatchesReference(t *testing.T) {
	tk := load(t)
	ref := loadRef(t)
	check := func(piece string) {
		t.Helper()
		if got, want := tk.bpe(piece, nil), ref.bpe(piece); !reflect.DeepEqual(got, want) {
			t.Fatalf("bpe(%q) = %v, reference %v", piece, got, want)
		}
	}
	for _, s := range samples {
		for _, p := range tk.pretokenize(s) {
			check(p)
		}
	}
	rng := rand.New(rand.NewSource(1))
	alphabet := []rune("abcdefghijklmnopqrstuvwxyz ABCZ.,!?'-0123456789éüß你好🙂\n")
	for i := 0; i < 5000; i++ {
		n := 1 + rng.Intn(60)
		var sb strings.Builder
		for j := 0; j < n; j++ {
			sb.WriteRune(alphabet[rng.Intn(len(alphabet))])
		}
		check(sb.String())
	}
	check(strings.Repeat("a", 300))
	check(strings.Repeat("ab", 150))
	check(strings.Repeat("!", 200))
}

// Hostile inputs of a mebibyte encode in well under a second and round-trip, to their NFC: the last three are for
// the normalizer, half a million marks to put in order and as many characters to compose.
func TestHostile(t *testing.T) {
	tk := load(t)
	const mib = 1 << 20
	for name, s := range map[string]string{
		"a": strings.Repeat("a", mib), "bang": strings.Repeat("!", mib), "space": strings.Repeat(" ", mib), "lt": strings.Repeat("<", mib),
		"special": strings.Repeat("<|im_start|>", mib/12), "accent": strings.Repeat("é", mib/2), "emoji": strings.Repeat("😀", mib/4),
		"mixed": strings.Repeat("a!", mib/2), "newlines": strings.Repeat("\n", mib),
		"marks": strings.Repeat("\u0301\u0316", mib/4), "accents": strings.Repeat("e\u0301", mib/3), "jamo": strings.Repeat("\u1112\u1161\u11ab", mib/9),
	} {
		for _, enc := range []func(string) ([]int32, error){tk.Encode, tk.EncodeText} {
			t0 := time.Now()
			ids, err := enc(s)
			if err != nil {
				t.Fatal(err)
			}
			if d := time.Since(t0); d > 10*time.Second { // 0.1-0.4 s plain, ~4-6 s under -race; quadratic BPE never finishes
				t.Errorf("%s: encoding 1 MiB took %s", name, d)
			}
			if tk.Decode(ids) != nfc(s) {
				t.Errorf("%s did not round trip", name)
			}
		}
	}
	bad := make([]byte, mib)
	rand.New(rand.NewSource(9)).Read(bad)
	t0 := time.Now()
	ids, _ := tk.EncodeText(string(bad))
	if d := time.Since(t0); d > 10*time.Second || tk.Decode(ids) != nfc(string(bad)) {
		t.Errorf("random bytes: took %s, round trip ok=%v", d, tk.Decode(ids) == nfc(string(bad)))
	}
}

func TestTooLong(t *testing.T) {
	tk := &Tokenizer{}
	if _, err := tk.EncodeText(strings.Repeat("a", MaxInputBytes+1)); !errors.Is(err, ErrTooLong) {
		t.Fatalf("got %v, want ErrTooLong", err)
	}
}

func BenchmarkEncodeProse(b *testing.B) {
	tk := load(b)
	text := strings.Repeat(strings.Join(samples, " "), 200) // ~130 KB
	b.SetBytes(int64(len(text)))
	for b.Loop() {
		if _, err := tk.EncodeText(text); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEncodeRunA(b *testing.B) {
	tk := load(b)
	text := strings.Repeat("a", 1<<20)
	b.SetBytes(int64(len(text)))
	for b.Loop() {
		tk.EncodeText(text)
	}
}

func BenchmarkLoad(b *testing.B) {
	load(b)
	for b.Loop() {
		if _, err := Load(modelDir); err != nil {
			b.Fatal(err)
		}
	}
}

// pretokenize splits s into pieces (a test helper).
func (t *Tokenizer) pretokenize(s string) []string {
	var out []string
	for i := 0; i < len(s); {
		j := t.pieceEnd(s, i)
		out = append(out, s[i:j])
		i = j
	}
	return out
}

// The 27B tokenizer shares the vocab and merges but its pretokenizer has no \p{M}: combining marks split off.
func TestTokenizer27B(t *testing.T) {
	dir := "../../models/Qwen3.8-27B-MLX-4bit"
	if _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); err != nil {
		t.Skip(err)
	}
	tk, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if tk.marks {
		t.Fatal("the 27B pretokenizer must not treat marks as letters")
	}
	got, err := tk.EncodeText("नमस्ते")
	if want := []int32{58069, 84237, 75681, 196965, 33228}; err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, %v; want %v", got, err, want)
	}
}

func TestLegacyMerges(t *testing.T) {
	enc, _ := byteTables()
	vocab := map[string]int32{}
	for i, r := range enc {
		vocab[string(r)] = int32(i)
	}
	vocab["he"], vocab["hel"], vocab["Ġw"] = 256, 257, 258
	write := func(merges any) (*Tokenizer, error) {
		dir := t.TempDir()
		b, err := json.Marshal(map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocab, "merges": merges}})
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		return Load(dir)
	}
	pairs, err := write([][2]string{{"h", "e"}, {"he", "l"}, {"Ġ", "w"}})
	if err != nil {
		t.Fatal(err)
	}
	legacy, err := write([]string{"h e", "he l", "Ġ w"})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(pairs.merges, legacy.merges) {
		t.Fatalf("merges differ: %v vs %v", pairs.merges, legacy.merges)
	}
	got, err := legacy.EncodeText("hello world")
	if want := []int32{257, 'l', 'o', 258, 'o', 'r', 'l', 'd'}; err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("legacy merges encode %v, %v; want %v", got, err, want)
	}
	for _, bad := range [][]string{{"hel"}, {"h e l"}} {
		if _, err := write(bad); err == nil {
			t.Errorf("merges %q accepted", bad)
		}
	}
}

// With ignore_merges (Qwen4) a piece that is a vocab entry is that token even where the merges lead elsewhere, and a
// piece that is none is merged as ever.
func TestIgnoreMerges(t *testing.T) {
	enc, _ := byteTables()
	vocab := map[string]int32{}
	for i, r := range enc {
		vocab[string(r)] = int32(i)
	}
	vocab["he"], vocab["ll"], vocab["hell"], vocab["Ġhello"] = 256, 257, 258, 259 // no merge makes 258 or 259
	load := func(ignore bool) *Tokenizer {
		dir := t.TempDir()
		b, err := json.Marshal(map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocab, "ignore_merges": ignore,
			"merges": [][2]string{{"h", "e"}, {"l", "l"}}}})
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		tk, err := Load(dir)
		if err != nil {
			t.Fatal(err)
		}
		return tk
	}
	for _, c := range []struct {
		ignore bool
		want   []int32
	}{
		{false, []int32{256, 257, ' ', 256, 257, 'o', ' ', 256, 257, 'o', 's'}},
		{true, []int32{258, 259, ' ', 256, 257, 'o', 's'}},
	} {
		if got, err := load(c.ignore).EncodeText("hell hello hellos"); err != nil || !reflect.DeepEqual(got, c.want) {
			t.Errorf("ignore_merges %v: got %v, %v; want %v", c.ignore, got, err, c.want)
		}
	}
}
