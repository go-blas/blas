package main

import (
	"bytes"
	"errors"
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
	pkgs, err := goList("../../..")
	if err != nil {
		t.Fatal(err)
	}
	if err := check(table, pkgs); err != nil {
		t.Fatal(err)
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
	var out, errb bytes.Buffer
	if code := run([]string{"-shard", "lapack"}, &out, &errb, list); code != 0 || out.String() != "github.com/go-blas/blas/lapack\n" {
		t.Fatalf("lapack: code %d, out %q, err %q", code, out.String(), errb.String())
	}

	// A flag the parser refused stops there: no second, usage message.
	out.Reset()
	errb.Reset()
	if code := run([]string{"-nope"}, &out, &errb, list); code != 2 || strings.Contains(errb.String(), "usage: shards") {
		t.Fatalf("bad flag: code %d, err %q", code, errb.String())
	}

	bad := func() ([]string, error) { return []string{"github.com/go-blas/blas/unassigned"}, nil }
	failing := func() ([]string, error) { return nil, errors.New("boom") }
	for _, c := range []struct {
		name string
		argv []string
		list func() ([]string, error)
		code int
		want string
	}{
		{"bad flag", []string{"-nope"}, list, 2, "flag provided but not defined"},
		{"no shard", nil, list, 2, "usage:"},
		{"stray arg", []string{"-shard", "ref", "x"}, list, 2, "usage:"},
		{"go list fails", []string{"-shard", "ref"}, failing, 1, "boom"},
		{"unassigned package", []string{"-shard", "ref"}, bad, 1, "is in no shard"},
		{"unknown shard", []string{"-shard", "nope"}, list, 1, `no shard named "nope"`},
	} {
		out.Reset()
		errb.Reset()
		code := run(c.argv, &out, &errb, c.list)
		if code != c.code || !strings.Contains(errb.String(), c.want) || out.Len() != 0 {
			t.Errorf("%s: code %d out %q err %q", c.name, code, out.String(), errb.String())
		}
	}
}
