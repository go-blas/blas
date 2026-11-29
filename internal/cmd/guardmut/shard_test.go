package main

import "testing"

// TestShardOf: the shards of one list partition it (every guard in exactly one
// shard), the empty spec keeps all, and a bad spec is refused.
func TestShardOf(t *testing.T) {
	var gs []guard
	for i := 0; i < 10; i++ {
		gs = append(gs, guard{file: "f.go", line: i})
	}
	seen := map[int]int{}
	for i := 0; i < 3; i++ {
		part, err := shardOf(gs, []string{"0/3", "1/3", "2/3"}[i])
		if err != nil {
			t.Fatal(err)
		}
		for _, g := range part {
			seen[g.line]++
		}
	}
	for i := range gs {
		if seen[i] != 1 {
			t.Errorf("guard %d is in %d shards", i, seen[i])
		}
	}
	if all, err := shardOf(gs, ""); err != nil || len(all) != 10 {
		t.Errorf("empty spec: %d guards, %v", len(all), err)
	}
}

// TestShardOfBad: each bad spec has its own test, the one that would divide by
// zero last, so that a missing check is an assertion before it is a panic.
func TestShardOfBad1(t *testing.T) { badShard(t, "3/3") }
func TestShardOfBad2(t *testing.T) { badShard(t, "-1/3") }
func TestShardOfBad3(t *testing.T) { badShard(t, "x") }
func TestShardOfBad4(t *testing.T) { badShard(t, "1") }
func TestShardOfBad5(t *testing.T) { badShard(t, "0/0") }

func badShard(t *testing.T, spec string) {
	t.Helper()
	if _, err := shardOf([]guard{{file: "f.go"}}, spec); err == nil {
		t.Errorf("%q accepted", spec)
	}
}
