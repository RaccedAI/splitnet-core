// Package version is the product version and commit stamped into a binary by -ldflags.
package version

import (
	"fmt"
	"os"
)

// Set by -ldflags "-X splitmeshai/internal/version.Version=... -X splitmeshai/internal/version.Commit=...".
var (
	Version = "dev"
	Commit  = "unknown"
)

// String is "VERSION COMMIT".
func String() string { return Version + " " + Commit }

// Print writes String to stdout.
func Print() { fmt.Println(String()) }

// Requested reports whether args ask for -version or --version.
func Requested(args []string) bool {
	for _, a := range args {
		if a == "-version" || a == "--version" {
			return true
		}
	}
	return false
}

// ExitIfRequested prints the version and exits when args ask for it.
func ExitIfRequested() {
	if Requested(os.Args[1:]) {
		Print()
		os.Exit(0)
	}
}
