// Command shards prints the packages one shard of the macOS test lane runs.
//
// The lane runs the module's packages on several runners; this program holds
// the ONE table that says which package goes where, and refuses a table that
// does not cover the module exactly: a package that no shard lists would never
// be tested on macOS, a package two shards list would be tested twice and its
// coverage counted twice, and a listed package that no longer exists is a
// stale row.
//
//	go run ./shards -shard lapack      (run from the module root's tree)
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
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

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr, func() ([]string, error) { return goList("../..") }))
}

// goList lists the packages of the module whose root is dir (this program
// lives in internal/cmd, a module of its own, so dir is two levels up).
func goList(dir string) ([]string, error) {
	cmd := exec.Command("go", "list", "./...")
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

func run(argv []string, stdout, stderr io.Writer, list func() ([]string, error)) int {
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
