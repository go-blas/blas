// Command shards prints the packages one shard of the macOS test lane runs.
//
// The lane runs the module's packages on several runners; this program holds
// the ONE table that says which package goes where, and refuses a table that
// does not cover the module exactly: a package that no shard lists would never
// be tested on macOS, a package two shards list would be tested twice and its
// coverage counted twice, and a listed package that no longer exists is a
// stale row.
//
// It also refuses an empty shard, and a table and a workflow matrix
// (.github/workflows/ci.yml) that do not name the same shards.
//
//	go run ./shards -shard lapack      (from anywhere inside the repository)
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// table maps a shard to its packages, by import path.
var table = map[string][]string{
	"lapack": {"github.com/go-blas/blas/lapack"},
	"ref":    {"github.com/go-blas/blas/internal/ref"},
	"rest": {
		"github.com/go-blas/blas",
		"github.com/go-blas/blas/internal/check",
		"github.com/go-blas/blas/internal/kernels",
		"github.com/go-blas/blas/internal/oracle",
		"github.com/go-blas/blas/netlib",
		"github.com/go-blas/blas/ozaki",
	},
}

// workflow is the CI workflow whose macOS matrix names the shards, relative to
// the repository root.
const workflow = ".github/workflows/ci.yml"

func main() {
	list, ci := sources(goEnvGOMOD)
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr, list, ci))
}

// sources returns what run reads from the repository: the packages of the
// library module and the text of the workflow, both found from the root that
// findRoot gives.
func sources(gomod func() (string, error)) (list func() ([]string, error), ci func() ([]byte, error)) {
	list = func() ([]string, error) {
		dir, err := findRoot(gomod)
		if err != nil {
			return nil, err
		}
		return goList(dir)
	}
	ci = func() ([]byte, error) {
		dir, err := findRoot(gomod)
		if err != nil {
			return nil, err
		}
		return os.ReadFile(filepath.Join(dir, workflow))
	}
	return list, ci
}

// goBinary is the go command; a variable so that a test can make it missing.
var goBinary = "go"

// goEnvGOMOD asks the go command for the go.mod of the module it is run in.
func goEnvGOMOD() (string, error) {
	out, err := exec.Command(goBinary, "env", "GOMOD").Output()
	if err != nil {
		return "", fmt.Errorf("go env GOMOD: %w", err)
	}
	return strings.TrimSpace(string(out)), nil
}

// findRoot returns the root of the library module, the nearest go.mod above the
// module this program lives in (internal/cmd, a module of its own), wherever
// in the tree the program is run from. gomod is the answer of `go env GOMOD`.
func findRoot(gomod func() (string, error)) (string, error) {
	mod, err := gomod()
	if err != nil {
		return "", err
	}
	if mod == "" || mod == os.DevNull {
		return "", errors.New("not inside a Go module: go env GOMOD is empty")
	}
	// One step per path element: past the filesystem root Dir returns its
	// argument, so the loop cannot run on.
	dir := filepath.Dir(filepath.Dir(mod))
	for i := strings.Count(dir, string(filepath.Separator)); i >= 0; i-- {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		dir = filepath.Dir(dir)
	}
	return "", fmt.Errorf("no go.mod above %s", mod)
}

// macosJob is the key of the workflow job whose matrix names the shards.
const macosJob = "test-macos"

var (
	jobStart = regexp.MustCompile(`(?m)^  ` + macosJob + `:[ \t]*$`)
	jobKey   = regexp.MustCompile(`(?m)^  [A-Za-z0-9_-]+:`)
)

// macosJobText returns the text of the macOS job: from its key to the next job
// key, so that a `- { shard: X }` line of another job is not read.
func macosJobText(ci []byte) ([]byte, error) {
	loc := jobStart.FindIndex(ci)
	if loc == nil {
		return nil, fmt.Errorf("no job %s in %s", macosJob, workflow)
	}
	rest := ci[loc[1]:]
	if next := jobKey.FindIndex(rest); next != nil {
		rest = rest[:next[0]]
	}
	return rest, nil
}

// matrixShards reads the shard names of the macOS job's matrix in the workflow
// text: the lines of the form `- { shard: NAME }` inside that job.
func matrixShards(ci []byte) ([]string, error) {
	job, err := macosJobText(ci)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, m := range matrixLine.FindAllSubmatch(job, -1) {
		names = append(names, string(m[1]))
	}
	if len(names) == 0 {
		return nil, fmt.Errorf("no `- { shard: NAME }` line in %s", workflow)
	}
	return names, nil
}

var matrixLine = regexp.MustCompile(`(?m)^\s*-\s*\{\s*shard:\s*([A-Za-z0-9_-]+)\s*\}\s*$`)

// checkMatrix refuses a table and a workflow matrix that do not name the same
// shards: a shard of the matrix the table lacks fails at run time, a shard of
// the table the matrix lacks would never run.
func checkMatrix(tbl map[string][]string, matrix []string) error {
	var problems []string
	inMatrix := map[string]bool{}
	for _, name := range matrix {
		if inMatrix[name] {
			problems = append(problems, fmt.Sprintf("shard %s is twice in the matrix of %s", name, workflow))
		}
		inMatrix[name] = true
		if _, ok := tbl[name]; !ok {
			problems = append(problems, fmt.Sprintf("shard %s is in the matrix of %s but not in the table", name, workflow))
		}
	}
	for name := range tbl {
		if !inMatrix[name] {
			problems = append(problems, fmt.Sprintf("shard %s is in the table but not in the matrix of %s", name, workflow))
		}
	}
	if len(problems) == 0 {
		return nil
	}
	sort.Strings(problems)
	return fmt.Errorf("the shard table and the workflow disagree:\n  %s", strings.Join(problems, "\n  "))
}

// goList lists the packages of the module whose root is dir.
func goList(dir string) ([]string, error) {
	cmd := exec.Command(goBinary, "list", "./...")
	cmd.Dir = dir
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("go list ./... in %s: %w", dir, err)
	}
	return strings.Fields(string(out)), nil
}

// check refuses a table that is not an exact partition of pkgs.
func check(tbl map[string][]string, pkgs []string) error {
	owner := map[string]string{}
	var problems []string
	names := make([]string, 0, len(tbl))
	for name := range tbl {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		if len(tbl[name]) == 0 {
			problems = append(problems, fmt.Sprintf("shard %s is empty", name))
		}
		for _, p := range tbl[name] {
			if prev, ok := owner[p]; ok {
				problems = append(problems, fmt.Sprintf("%s is in two shards: %s and %s", p, prev, name))
				continue
			}
			owner[p] = name
		}
	}
	exists := map[string]bool{}
	for _, p := range pkgs {
		exists[p] = true
		if _, ok := owner[p]; !ok {
			problems = append(problems, fmt.Sprintf("%s is in no shard", p))
		}
	}
	for p, name := range owner {
		if !exists[p] {
			problems = append(problems, fmt.Sprintf("%s (shard %s) is not a package of the module", p, name))
		}
	}
	if len(problems) == 0 {
		return nil
	}
	sort.Strings(problems)
	return fmt.Errorf("the shard table is not a partition of the module:\n  %s", strings.Join(problems, "\n  "))
}

func run(argv []string, stdout, stderr io.Writer, list func() ([]string, error), ci func() ([]byte, error)) int {
	fs := flag.NewFlagSet("shards", flag.ContinueOnError)
	fs.SetOutput(stderr)
	shard := fs.String("shard", "", "the shard whose packages to print")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || *shard == "" {
		fmt.Fprintln(stderr, "usage: shards -shard NAME")
		return 2
	}
	pkgs, err := list()
	if err != nil {
		fmt.Fprintln(stderr, "shards:", err)
		return 1
	}
	// The partition is checked before any shard is answered, so every shard
	// of the lane fails when one package is unassigned.
	if err := check(table, pkgs); err != nil {
		fmt.Fprintln(stderr, "shards:", err)
		return 1
	}
	text, err := ci()
	if err != nil {
		fmt.Fprintln(stderr, "shards:", err)
		return 1
	}
	matrix, err := matrixShards(text)
	if err == nil {
		err = checkMatrix(table, matrix)
	}
	if err != nil {
		fmt.Fprintln(stderr, "shards:", err)
		return 1
	}
	mine, ok := table[*shard]
	if !ok {
		fmt.Fprintf(stderr, "shards: no shard named %q\n", *shard)
		return 1
	}
	for _, p := range mine {
		fmt.Fprintln(stdout, p)
	}
	return 0
}
