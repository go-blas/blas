package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCheck(t *testing.T) {
	tbl := map[string][]string{"a": {"p/x", "p/y"}, "b": {"p/z"}}
	if err := check(tbl, []string{"p/x", "p/y", "p/z"}); err != nil {
		t.Fatalf("exact partition refused: %v", err)
	}
	cases := []struct {
		name string
		tbl  map[string][]string
		pkgs []string
		want string
	}{
		{"in no shard", tbl, []string{"p/x", "p/y", "p/z", "p/new"}, "p/new is in no shard"},
		{"in two shards", map[string][]string{"a": {"p/x"}, "b": {"p/x", "p/z"}}, []string{"p/x", "p/z"}, "p/x is in two shards: a and b"},
		{"twice in one shard", map[string][]string{"a": {"p/x", "p/x"}}, []string{"p/x"}, "p/x is in two shards: a and a"},
		{"stale row", tbl, []string{"p/x", "p/y"}, "p/z (shard b) is not a package"},
	}
	for _, c := range cases {
		err := check(c.tbl, c.pkgs)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want it to contain %q", c.name, err, c.want)
		}
	}
}

// TestTableIsAPartitionOfTheModule runs the real table against the real
// module: adding a package without assigning it fails here before CI does.
func TestTableIsAPartitionOfTheModule(t *testing.T) {
	root, err := findRoot(goEnvGOMOD)
	if err != nil {
		t.Fatal(err)
	}
	pkgs, err := goList(root)
	if err != nil {
		t.Fatal(err)
	}
	if err := check(table, pkgs); err != nil {
		t.Fatal(err)
	}
}

// TestTableNamesTheShardsOfTheWorkflow runs the real table against the real
// workflow.
func TestTableNamesTheShardsOfTheWorkflow(t *testing.T) {
	root, err := findRoot(goEnvGOMOD)
	if err != nil {
		t.Fatal(err)
	}
	text, err := os.ReadFile(filepath.Join(root, workflow))
	if err != nil {
		t.Fatal(err)
	}
	matrix, err := matrixShards(text)
	if err != nil {
		t.Fatal(err)
	}
	if err := checkMatrix(table, matrix); err != nil {
		t.Fatal(err)
	}
}

func TestCheckRefusesAnEmptyShard(t *testing.T) {
	for name, tbl := range map[string]map[string][]string{
		"nil rows":   {"a": {"p/x"}, "b": nil},
		"empty rows": {"a": {"p/x"}, "b": {}},
	} {
		err := check(tbl, []string{"p/x"})
		if err == nil || !strings.Contains(err.Error(), "shard b is empty") {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestCheckMatrix(t *testing.T) {
	tbl := map[string][]string{"a": {"p/x"}, "b": {"p/y"}}
	if err := checkMatrix(tbl, []string{"b", "a"}); err != nil {
		t.Fatalf("same shards refused: %v", err)
	}
	for _, c := range []struct {
		name   string
		matrix []string
		want   string
	}{
		{"matrix lacks a table shard", []string{"a"}, "shard b is in the table but not in the matrix"},
		{"table lacks a matrix shard", []string{"a", "b", "c"}, "shard c is in the matrix of .github/workflows/ci.yml but not in the table"},
		{"shard twice", []string{"a", "b", "b"}, "shard b is twice in the matrix"},
	} {
		err := checkMatrix(tbl, c.matrix)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want %q", c.name, err, c.want)
		}
	}
}

func TestMatrixShards(t *testing.T) {
	text := []byte("jobs:\n  x:\n    strategy:\n      matrix:\n        shard: [0, 1]\n  test-macos:\n    strategy:\n      matrix:\n        include:\n          # a comment\n          - { shard: lapack }\n          -   {shard: ref}\n  y:\n    strategy:\n      matrix:\n        include:\n          - { shard: decoy }\n")
	got, err := matrixShards(text)
	if err != nil || strings.Join(got, ",") != "lapack,ref" {
		t.Fatalf("got %v, %v", got, err)
	}
	// A shard line in a job BEFORE test-macos is not read either, and a
	// test-macos job that is the last one is read to the end.
	text = []byte("jobs:\n  y:\n    include:\n      - { shard: decoy }\n  test-macos:\n    include:\n      - { shard: ref }\n")
	if got, err := matrixShards(text); err != nil || strings.Join(got, ",") != "ref" {
		t.Fatalf("got %v, %v", got, err)
	}
	// Only another job has rows: the macOS job has none, so it is refused.
	text = []byte("jobs:\n  test-macos:\n    steps: []\n  y:\n    include:\n      - { shard: decoy }\n")
	if got, err := matrixShards(text); err == nil || got != nil {
		t.Fatalf("a decoy row of another job was read: %v, %v", got, err)
	}
	if got, err := matrixShards([]byte("jobs:\n  y:\n    - { shard: ref }\n")); err == nil || got != nil || !strings.Contains(err.Error(), "no job test-macos") {
		t.Fatalf("a workflow without the macOS job was accepted: %v, %v", got, err)
	}
	if got, err := matrixShards([]byte("jobs: {}\n")); err == nil || got != nil {
		t.Fatalf("a workflow without a shard list was accepted: %v, %v", got, err)
	}
}

func TestSourcesRefuseWhenTheRootIsNotFound(t *testing.T) {
	failing := func() (string, error) { return "", errors.New("no root") }
	list, ci := sources(failing)
	if pkgs, err := list(); err == nil || pkgs != nil || !strings.Contains(err.Error(), "no root") {
		t.Fatalf("list: %v, %v", pkgs, err)
	}
	if text, err := ci(); err == nil || text != nil || !strings.Contains(err.Error(), "no root") {
		t.Fatalf("ci: %q, %v", text, err)
	}
	list, ci = sources(goEnvGOMOD)
	if pkgs, err := list(); err != nil || len(pkgs) == 0 {
		t.Fatalf("list: %v, %v", pkgs, err)
	}
	if text, err := ci(); err != nil || !strings.Contains(string(text), "shard:") {
		t.Fatalf("ci: %v", err)
	}
}

func TestGoEnvGOMODRefusesAMissingGo(t *testing.T) {
	old := goBinary
	goBinary = "no-such-go-command"
	defer func() { goBinary = old }()
	if mod, err := goEnvGOMOD(); err == nil || mod != "" || !strings.Contains(err.Error(), "go env GOMOD") {
		t.Fatalf("%q, %v", mod, err)
	}
}

func TestFindRoot(t *testing.T) {
	root := t.TempDir()
	sub := filepath.Join(root, "internal", "cmd")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, d := range []string{root, sub} {
		if err := os.WriteFile(filepath.Join(d, "go.mod"), []byte("module m\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := findRoot(func() (string, error) { return filepath.Join(sub, "go.mod"), nil })
	if err != nil || got != root {
		t.Fatalf("root %q, err %v, want %q", got, err, root)
	}

	// No go.mod above the tools' own module.
	lone := t.TempDir()
	if err := os.WriteFile(filepath.Join(lone, "go.mod"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := findRoot(func() (string, error) { return filepath.Join(lone, "go.mod"), nil }); err == nil || !strings.Contains(err.Error(), "no go.mod above") {
		t.Fatalf("a missing library module was accepted: %q, %v", got, err)
	}
	for _, mod := range []string{"", os.DevNull} {
		if got, err := findRoot(func() (string, error) { return mod, nil }); err == nil || !strings.Contains(err.Error(), "not inside a Go module") {
			t.Fatalf("GOMOD %q accepted: %q, %v", mod, got, err)
		}
	}
	if _, err := findRoot(func() (string, error) { return "", errors.New("boom") }); err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("a failing go env was accepted: %v", err)
	}
}

func TestGoListUsesGoBinary(t *testing.T) {
	old := goBinary
	goBinary = "no-such-go-command"
	defer func() { goBinary = old }()
	if pkgs, err := goList(t.TempDir()); err == nil || pkgs != nil || !strings.Contains(err.Error(), "no-such-go-command") {
		t.Fatalf("goList ignored goBinary: %v, %v", pkgs, err)
	}
}

func TestGoListRefusesADirectoryThatIsNoModule(t *testing.T) {
	pkgs, err := goList(t.TempDir())
	if err == nil || pkgs != nil || !strings.Contains(err.Error(), "go list ./... in") {
		t.Fatalf("pkgs %v, err %v", pkgs, err)
	}
}

func TestRun(t *testing.T) {
	list := func() ([]string, error) {
		var all []string
		for _, ps := range table {
			all = append(all, ps...)
		}
		return all, nil
	}
	ci := func() ([]byte, error) {
		return []byte("jobs:\n  test-macos:\n    - { shard: lapack }\n    - { shard: ref }\n    - { shard: rest }\n"), nil
	}
	var out, errb bytes.Buffer
	if code := run([]string{"-shard", "lapack"}, &out, &errb, list, ci); code != 0 || out.String() != "github.com/go-blas/blas/lapack\n" {
		t.Fatalf("lapack: code %d, out %q, err %q", code, out.String(), errb.String())
	}

	// A flag the parser refused stops there: no second, usage message.
	out.Reset()
	errb.Reset()
	if code := run([]string{"-nope"}, &out, &errb, list, ci); code != 2 || strings.Contains(errb.String(), "usage: shards") {
		t.Fatalf("bad flag: code %d, err %q", code, errb.String())
	}

	bad := func() ([]string, error) { return []string{"github.com/go-blas/blas/unassigned"}, nil }
	failing := func() ([]string, error) { return nil, errors.New("boom") }
	ciFails := func() ([]byte, error) { return nil, errors.New("no workflow") }
	ciShort := func() ([]byte, error) { return []byte("jobs:\n  test-macos:\n    - { shard: lapack }\n"), nil }
	ciEmpty := func() ([]byte, error) { return []byte("jobs:\n  test-macos:\n    steps: []\n"), nil }
	for _, c := range []struct {
		name string
		argv []string
		list func() ([]string, error)
		ci   func() ([]byte, error)
		code int
		want string
	}{
		{"bad flag", []string{"-nope"}, list, ci, 2, "flag provided but not defined"},
		{"no shard", nil, list, ci, 2, "usage:"},
		{"stray arg", []string{"-shard", "ref", "x"}, list, ci, 2, "usage:"},
		{"go list fails", []string{"-shard", "ref"}, failing, ci, 1, "boom"},
		{"unassigned package", []string{"-shard", "ref"}, bad, ci, 1, "is in no shard"},
		{"workflow unreadable", []string{"-shard", "ref"}, list, ciFails, 1, "no workflow"},
		{"matrix lacks a shard", []string{"-shard", "ref"}, list, ciShort, 1, "in the table but not in the matrix"},
		{"no matrix", []string{"-shard", "ref"}, list, ciEmpty, 1, "no `- { shard: NAME }` line"},
		{"unknown shard", []string{"-shard", "nope"}, list, ci, 1, `no shard named "nope"`},
	} {
		out.Reset()
		errb.Reset()
		code := run(c.argv, &out, &errb, c.list, c.ci)
		if code != c.code || !strings.Contains(errb.String(), c.want) || out.Len() != 0 {
			t.Errorf("%s: code %d out %q err %q", c.name, code, out.String(), errb.String())
		}
	}
}
