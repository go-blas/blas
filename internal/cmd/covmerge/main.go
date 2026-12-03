// Command covmerge sums Go coverage profiles into one.
//
// The macOS lane of the test gate runs its packages on separate runners, each
// with `-coverpkg` naming the whole module, so a block covered by another
// package's tests is covered in the shard that ran those tests. Neither profile
// alone is the module's; their sum is, and covblocks must read the sum:
// given several profiles it counts each file's blocks separately and would call
// a block uncovered on the strength of the shard that never ran its tests.
//
// covmerge refuses what would make a sum meaningless: profiles of different
// modes, two entries for one block that disagree about its statement count, and
// an empty result (a merge that read nothing must not look like a merge of
// nothing).
//
//	go run ./covmerge -o cover.out shard1.out shard2.out shard3.out
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"

	"golang.org/x/tools/cover"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

type key struct {
	file           string
	sl, sc, el, ec int
}

func run(argv []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("covmerge", flag.ContinueOnError)
	fs.SetOutput(stderr)
	out := fs.String("o", "", "the merged profile to write")
	needs := fs.String("needs", "", "the result of the jobs this one needs; anything but \"success\" is refused")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	// -needs is the workflow's `needs.<job>.result`. A job that depends on
	// another is SKIPPED when it fails, and a skipped required check counts as
	// passing; the gate therefore runs `if: always()` and asks here, first,
	// whether the shards succeeded. Given and not "success" (failure,
	// cancelled, skipped, or an expression that came out empty) is a refusal.
	needsGiven := false
	fs.Visit(func(f *flag.Flag) { needsGiven = needsGiven || f.Name == "needs" })
	if needsGiven && *needs != "success" {
		fmt.Fprintf(stderr, "covmerge: the shards' result is %q, not \"success\"\n", *needs)
		return 1
	}
	if needsGiven && *out == "" && fs.NArg() == 0 {
		return 0
	}
	if *out == "" || fs.NArg() == 0 {
		fmt.Fprintln(stderr, "usage: covmerge -o merged.out profile [profile...]")
		return 2
	}
	text, n, err := merge(fs.Args())
	if err != nil {
		fmt.Fprintf(stderr, "covmerge: %v\n", err)
		return 2
	}
	if err := os.WriteFile(*out, []byte(text), 0o644); err != nil {
		fmt.Fprintf(stderr, "covmerge: %v\n", err)
		return 2
	}
	fmt.Fprintf(stdout, "covmerge: %d profile(s), %d block(s) -> %s\n", fs.NArg(), n, *out)
	return 0
}

// merge returns the text of the summed profile and its block count.
func merge(paths []string) (string, int, error) {
	var mode string
	count := map[key]int{}
	stmts := map[key]int{}
	for _, path := range paths {
		profiles, err := cover.ParseProfiles(path)
		if err != nil {
			return "", 0, fmt.Errorf("%s: %w", path, err)
		}
		// Every input must hold blocks: a shard whose profile is only its
		// `mode:` line would otherwise vanish from the sum while the others
		// keep it non-empty, and the packages only that shard covers would
		// leave the gate unseen.
		inFile := 0
		for _, p := range profiles {
			inFile += len(p.Blocks)
		}
		if inFile == 0 {
			return "", 0, fmt.Errorf("%s: the profile holds no blocks at all: a shard that measured nothing", path)
		}
		for _, p := range profiles {
			if mode == "" {
				mode = p.Mode
			} else if p.Mode != mode {
				return "", 0, fmt.Errorf("%s: mode %q, earlier profiles %q", path, p.Mode, mode)
			}
			for _, b := range p.Blocks {
				k := key{p.FileName, b.StartLine, b.StartCol, b.EndLine, b.EndCol}
				if old, ok := stmts[k]; ok && old != b.NumStmt {
					return "", 0, fmt.Errorf("%s: block %s:%d.%d,%d.%d has %d statements, earlier %d",
						path, k.file, k.sl, k.sc, k.el, k.ec, b.NumStmt, old)
				}
				stmts[k] = b.NumStmt
				count[k] += b.Count
			}
		}
	}
	keys := make([]key, 0, len(count))
	for k := range count {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		a, b := keys[i], keys[j]
		switch {
		case a.file != b.file:
			return a.file < b.file
		case a.sl != b.sl:
			return a.sl < b.sl
		case a.sc != b.sc:
			return a.sc < b.sc
		case a.el != b.el:
			return a.el < b.el
		}
		return a.ec < b.ec
	})
	var sb strings.Builder
	fmt.Fprintf(&sb, "mode: %s\n", mode)
	for _, k := range keys {
		fmt.Fprintf(&sb, "%s:%d.%d,%d.%d %d %d\n", k.file, k.sl, k.sc, k.el, k.ec, stmts[k], count[k])
	}
	return sb.String(), len(keys), nil
}
