// Command guardmut checks every argument guard of the library by mutation.
//
// A guard is a line of a non-test source file that ends with the marker
// "// guard": an `if cond {` or a tagless `case cond:`. For each one the tool
// disables it (the condition becomes `(cond) && false`), runs the tests of the
// root module except the fuzz targets, and classifies the outcome:
//
//	killed    the tests failed by an assertion: the guard is tested
//	panic     the tests died of a panic: the missing guard was found by the
//	          language, not by an assertion, and the test must be made to assert
//	survived  the tests passed: the guard is untested (or redundant)
//	invalid   the mutant did not build
//
// Each mutant runs in two phases: first only the argument-check tests (-fast);
// if they fail by an assertion the guard is killed, otherwise the full -short
// run decides, as before. The verdicts of both ways were compared guard by
// guard on 321 guards and are identical.
//
// It exits 1 unless every guard is killed. The source is restored after each
// mutant, and on exit. Run from internal/cmd:
//
//	go run ./guardmut -root ../..
package main

import (
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

const marker = "// guard"

type guard struct {
	file string
	line int // 0-based
}

func main() {
	root := flag.String("root", ".", "the repository root")
	only := flag.String("only", "", "mutate only the guards of files whose path contains one of these comma-separated strings (default: all)")
	shard := flag.String("shard", "", "mutate only the guards at positions i, i+n, i+2n... of the list (after -only), from \"i/n\"; n shards together are the whole list")
	flag.StringVar(&testPkgs, "pkgs", "./...", "the packages to run the tests of, for each mutant")
	flag.StringVar(&testRun, "run", "", "run only the tests matching this regexp (go test -run), for each mutant; default: all but the fuzz targets")
	flag.StringVar(&testFast, "fast", defaultFast, "phase one, for each mutant: run only the tests matching this regexp, and accept \"killed\" if they fail by an assertion; otherwise fall back to the full run. Empty disables the phase")
	flag.BoolVar(&testShort, "short", true, "pass -short to go test (guards are argument checks: no large-n test kills one; verified by comparing the verdict sets)")
	flag.Parse()
	guards, err := find(*root)
	if err != nil {
		fmt.Fprintln(os.Stderr, "guardmut:", err)
		os.Exit(2)
	}
	if *only != "" {
		guards = filter(guards, strings.Split(*only, ","))
	}
	if guards, err = shardOf(guards, *shard); err != nil {
		fmt.Fprintln(os.Stderr, "guardmut:", err)
		os.Exit(2)
	}
	if len(guards) == 0 {
		fmt.Fprintln(os.Stderr, "guardmut: no guard found")
		os.Exit(2)
	}
	if out, ok := run(*root, testRun); !ok {
		fmt.Fprintln(os.Stderr, "guardmut: the unmutated tests fail:\n"+out)
		os.Exit(2)
	}
	bad := 0
	for _, g := range guards {
		verdict, text := mutate(*root, g)
		fmt.Printf("%-9s %s:%d  %s\n", verdict, g.file, g.line+1, text)
		if verdict != "killed" {
			bad++
		}
	}
	fmt.Printf("%d guards, %d not killed by an assertion\n", len(guards), bad)
	if bad > 0 {
		os.Exit(1)
	}
}

// testPkgs is the package pattern the tests of each mutant run on.
var testPkgs, testRun = "./...", ""

// testFast is the phase-one test selection; testShort adds -short.
var (
	testFast  string
	testShort bool
)

// defaultFast selects the tests that assert an argument error: the Errors
// tests of the root package and of lapack, TestArgErrors and its relatives,
// the kernel wrapper refusals and the strided-gemm bound and scalar rules.
const defaultFast = `Errors$|AgreeOnArguments|WrappersRefuse|GemmStridedBound|GemmStridedScalarRules`

// filter keeps the guards of the files whose path contains one of subs.
func filter(gs []guard, subs []string) []guard {
	var out []guard
	for _, g := range gs {
		for _, s := range subs {
			if strings.Contains(g.file, s) {
				out = append(out, g)
				break
			}
		}
	}
	return out
}

// shardOf keeps the guards whose position in gs is congruent to i modulo n, from
// a spec "i/n" with 0 <= i < n (the empty spec keeps all): the shards partition
// the guards, so n CI jobs together cover exactly what one job does.
func shardOf(gs []guard, spec string) ([]guard, error) {
	if spec == "" {
		return gs, nil
	}
	var i, n int
	if _, err := fmt.Sscanf(spec, "%d/%d", &i, &n); err != nil || n < 1 || i < 0 || i >= n {
		return nil, fmt.Errorf("-shard %q: want i/n with 0 <= i < n", spec)
	}
	var out []guard
	for k, g := range gs {
		if k%n == i {
			out = append(out, g)
		}
	}
	return out, nil
}

// find lists the guard lines of the non-test sources of the root module.
func find(root string) ([]guard, error) {
	var gs []guard
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(root, path)
		if d.IsDir() && (rel == ".git" || rel == filepath.Join("internal", "cmd") || strings.Contains(rel, "asmgen")) {
			return filepath.SkipDir
		}
		if d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		src, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		for i, line := range strings.Split(string(src), "\n") {
			if strings.HasSuffix(strings.TrimSpace(line), marker) {
				gs = append(gs, guard{rel, i})
			}
		}
		return nil
	})
	return gs, err
}

// disable returns the line with its condition made constant false.
func disable(line string) (string, bool) {
	body := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(line), marker))
	indent := line[:len(line)-len(strings.TrimLeft(line, "\t "))]
	switch {
	case strings.HasPrefix(body, "if ") && strings.HasSuffix(body, "{"):
		cond := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(body, "if "), "{"))
		init := ""
		if i := strings.Index(cond, "; "); i >= 0 {
			init, cond = cond[:i+2], cond[i+2:]
		}
		return indent + "if " + init + "(" + cond + ") && false {", true
	case strings.HasPrefix(body, "case ") && strings.HasSuffix(body, ":"):
		cond := strings.TrimSuffix(strings.TrimPrefix(body, "case "), ":")
		return indent + "case (" + cond + ") && false:", true
	}
	return "", false
}

func mutate(root string, g guard) (verdict, text string) {
	path := filepath.Join(root, g.file)
	orig, err := os.ReadFile(path)
	if err != nil {
		return "invalid", err.Error()
	}
	lines := strings.Split(string(orig), "\n")
	text = strings.TrimSpace(lines[g.line])
	mut, ok := disable(lines[g.line])
	if !ok {
		return "invalid", "not an if or case line: " + text
	}
	lines[g.line] = mut
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")), 0o644); err != nil {
		return "invalid", err.Error()
	}
	defer os.WriteFile(path, orig, 0o644)
	// Phase one: only the argument-check tests. A mutant they kill by an
	// assertion is killed; anything else (passed, panic, build failure) is
	// decided by the full run below, exactly as without this phase.
	if testFast != "" {
		fout, fpassed := run(root, testFast)
		if fastKilled(fout, fpassed) {
			return "killed", text
		}
	}
	out, passed := run(root, testRun)
	switch {
	case passed:
		return "survived", text
	case strings.Contains(out, "[build failed]") || strings.Contains(out, "[setup failed]"):
		return "invalid", text
	case strings.Contains(out, "\npanic: ") || strings.HasPrefix(out, "panic: ") || strings.Contains(out, "fatal error: "):
		return "panic", text
	case strings.Contains(out, "--- FAIL"):
		return "killed", text
	}
	return "invalid", text
}

// fastKilled reports whether the output of a phase-one run proves the mutant
// killed: the run failed by an assertion, not by a build failure, a setup
// failure, a panic or a fatal error.
func fastKilled(out string, passed bool) bool {
	return !passed && !strings.Contains(out, "[build failed]") && !strings.Contains(out, "[setup failed]") &&
		!strings.Contains(out, "\npanic: ") && !strings.HasPrefix(out, "panic: ") && !strings.Contains(out, "fatal error: ") &&
		strings.Contains(out, "--- FAIL")
}

// run runs the tests of the module at root, fuzz targets excluded, and reports
// the output and whether they passed.
func run(root, pattern string) (string, bool) {
	args := []string{"test", "-count=1", "-skip", "^Fuzz"}
	if testShort {
		args = append(args, "-short")
	}
	if pattern != "" {
		args = append(args, "-run", pattern)
	}
	cmd := exec.Command("go", append(args, testPkgs)...)
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	return string(out), err == nil
}
