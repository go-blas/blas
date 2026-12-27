package blas_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// readJudgedSources opens every Go file of netlib and internal/ref. They are
// compiled in a subprocess, which the test cache does not see; reading them
// here makes them inputs of the test, so that editing one invalidates a cached
// PASS. An import does not: the linker drops code the test binary never calls.
func readJudgedSources(t *testing.T) {
	for _, dir := range []string{"netlib", "internal/ref"} {
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for _, e := range entries {
			if !strings.HasSuffix(e.Name(), ".go") {
				continue
			}
			if _, err := os.ReadFile(filepath.Join(dir, e.Name())); err != nil {
				t.Fatal(err)
			}
			n++
		}
		if n == 0 {
			t.Fatalf("no Go file in %s", dir)
		}
	}
}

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
	readJudgedSources(t)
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
