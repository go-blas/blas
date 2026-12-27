package blas_test

import (
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"

	// The listing is read from a subprocess, which the test cache does not
	// see: without this import a change to netlib or internal/ref would not
	// invalidate a cached PASS.
	_ "github.com/go-blas/blas/netlib"
)

// fusedInstr matches a line of `-gcflags=-S` output holding a fused
// multiply-add in a source file of netlib or of internal/ref, on every
// architecture that has one.
var fusedInstr = regexp.MustCompile(`\(([^()]*/(?:netlib|internal/ref)/[^()/]*\.go:\d+)\)\s+V?FN?M(?:ADD|SUB)\w*\s`)

// testNoFusedInstruction compiles netlib for every architecture whose compiler
// fuses x*y+z and reads the instructions: an operand pair pins one expression,
// this covers all of them, the generic internal/ref routines included, which are
// compiled where netlib instantiates them.
func testNoFusedInstruction(t *testing.T) {
	if runtime.GOOS == "js" || runtime.GOOS == "wasip1" || runtime.GOOS == "ios" {
		t.Skip("no subprocess on " + runtime.GOOS)
	}
	goTool, err := exec.LookPath("go")
	if err != nil {
		t.Skip("no go command")
	}
	if testing.Short() {
		t.Skip("cross-compiles netlib")
	}
	for _, target := range []struct{ arch, level string }{
		{"amd64", "GOAMD64=v3"},
		{"arm64", ""},
		{"loong64", ""},
		{"ppc64le", ""},
		{"riscv64", ""},
		{"s390x", ""},
	} {
		t.Run(target.arch, func(t *testing.T) {
			cmd := exec.Command(goTool, "build", "-gcflags=github.com/go-blas/blas/...=-S", "./netlib")
			cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH="+target.arch, "CGO_ENABLED=0")
			if target.level != "" {
				cmd.Env = append(cmd.Env, target.level)
			}
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("go build: %v\n%.2000s", err, out)
			}
			// Without the listing there is nothing to judge.
			if !strings.Contains(string(out), "/internal/ref/larrj.go:") {
				t.Fatalf("no listing of internal/ref in %d bytes of output", len(out))
			}
			var sites []string
			for _, m := range fusedInstr.FindAllStringSubmatch(string(out), -1) {
				sites = append(sites, m[1])
			}
			slices.Sort(sites)
			for _, s := range slices.Compact(sites) {
				t.Errorf("fused multiply-add at %s: write the product as T(x*y)", s)
			}
		})
	}
}
