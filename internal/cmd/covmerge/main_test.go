package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func write(t *testing.T, dir, name, body string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestMergeSumsBlocks(t *testing.T) {
	d := t.TempDir()
	a := write(t, d, "a.out", "mode: atomic\nx/f.go:1.1,2.2 2 0\nx/f.go:3.1,4.2 1 5\n")
	b := write(t, d, "b.out", "mode: atomic\nx/f.go:1.1,2.2 2 7\nx/g.go:1.1,2.2 1 0\n")
	text, n, err := merge([]string{a, b})
	if err != nil {
		t.Fatal(err)
	}
	want := "mode: atomic\nx/f.go:1.1,2.2 2 7\nx/f.go:3.1,4.2 1 5\nx/g.go:1.1,2.2 1 0\n"
	if text != want || n != 3 {
		t.Fatalf("got %d blocks:\n%s\nwant:\n%s", n, text, want)
	}
}

func TestMergeRefusals(t *testing.T) {
	d := t.TempDir()
	atomic := write(t, d, "a.out", "mode: atomic\nx/f.go:1.1,2.2 2 1\n")
	set := write(t, d, "s.out", "mode: set\nx/f.go:1.1,2.2 2 1\n")
	stm := write(t, d, "n.out", "mode: atomic\nx/f.go:1.1,2.2 3 1\n")
	empty := write(t, d, "e.out", "mode: atomic\n")
	bad := write(t, d, "bad.out", "not a profile\n")
	for name, c := range map[string]struct {
		paths []string
		want  string
	}{
		"mode":    {[]string{atomic, set}, "mode"},
		"numstmt": {[]string{atomic, stm}, "statements"},
		"empty":   {[]string{empty}, "no blocks"},
		// one empty shard beside a shard with blocks: the merged total is
		// not empty, the shard's own profile is.
		"empty shard": {[]string{atomic, empty}, "e.out"},
		"malformed":   {[]string{bad}, "bad.out"},
		"missing":     {[]string{filepath.Join(d, "none.out")}, "none.out"},
	} {
		if _, _, err := merge(c.paths); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want it to mention %q", name, err, c.want)
		} else if (name == "malformed" || name == "missing") && strings.Contains(err.Error(), "no blocks") {
			// an unreadable file is not "an empty profile": say what failed
			t.Errorf("%s: err = %v, reports an empty profile instead of the parse failure", name, err)
		}
	}
}

func TestRun(t *testing.T) {
	d := t.TempDir()
	a := write(t, d, "a.out", "mode: atomic\nx/f.go:1.1,2.2 2 1\n")
	out := filepath.Join(d, "m.out")
	var so, se bytes.Buffer
	if rc := run([]string{"-o", out, a}, &so, &se); rc != 0 {
		t.Fatalf("rc %d: %s", rc, se.String())
	}
	got, err := os.ReadFile(out)
	if err != nil || string(got) != "mode: atomic\nx/f.go:1.1,2.2 2 1\n" {
		t.Fatalf("merged = %q, %v", got, err)
	}
	for name, argv := range map[string][]string{
		"no -o":      {a},
		"no profile": {"-o", out},
		"bad flag":   {"-zzz"},
		"bad input":  {"-o", out, filepath.Join(d, "none.out")},
		"bad output": {"-o", filepath.Join(d, "no", "dir", "m.out"), a},
	} {
		se.Reset()
		if rc := run(argv, &so, &se); rc != 2 {
			t.Errorf("%s: rc %d, want 2", name, rc)
		}
		if (name == "no -o" || name == "no profile") && !strings.Contains(se.String(), "usage:") {
			t.Errorf("%s: stderr %q does not say the usage", name, se.String())
		}
	}
	// The gate's first step: the shards' result alone, no profile.
	if rc := run([]string{"-needs", "success"}, &so, &se); rc != 0 {
		t.Errorf("-needs success: rc %d, want 0", rc)
	}
	for _, r := range []string{"failure", "cancelled", "skipped", ""} {
		se.Reset()
		if rc := run([]string{"-needs", r}, &so, &se); rc != 1 || !strings.Contains(se.String(), "not \"success\"") {
			t.Errorf("-needs %q: rc %d (%q), want 1 and a refusal", r, rc, se.String())
		}
		// a refusal comes before any merge, whatever else was given
		if rc := run([]string{"-needs", r, "-o", out, a}, &so, &se); rc != 1 {
			t.Errorf("-needs %q with a profile: rc %d, want 1", r, rc)
		}
	}
	if rc := run([]string{"-needs", "success", "-o", out, a}, &so, &se); rc != 0 {
		t.Errorf("-needs success with a profile: rc %d, want 0", rc)
	}
	if rc := run([]string{"-h"}, &so, &se); rc != 0 {
		t.Errorf("-h: rc %d, want 0", rc)
	}
}
