package version

import "testing"

func TestRequested(t *testing.T) {
	if !Requested([]string{"-version"}) || !Requested([]string{"--version"}) || Requested([]string{"-model", "x"}) {
		t.Fatal("version flag detection")
	}
}
