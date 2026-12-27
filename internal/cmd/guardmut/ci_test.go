package main

import (
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestCIShards: the guards job passes the length of its matrix list as the
// shard count, so the list must be 0 to n-1: a repeated or skipped number
// would leave guards in no shard with every job green.
func TestCIShards(t *testing.T) {
	b, err := os.ReadFile("../../../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	yml := strings.ReplaceAll(string(b), "\r\n", "\n")
	if !strings.Contains(yml, "go run ./guardmut -root ../.. -shard ${{ matrix.shard }}/${{ strategy.job-total }}\n") {
		t.Error("the guards job does not take its shard count from strategy.job-total")
	}
	lists := regexp.MustCompile(`(?m)^ +shard: \[([0-9, ]+)\]$`).FindAllStringSubmatch(yml, -1)
	if len(lists) != 1 {
		t.Fatalf("%d numeric shard lists, want 1", len(lists))
	}
	for i, s := range strings.Split(lists[0][1], ",") {
		if strings.TrimSpace(s) != strconv.Itoa(i) {
			t.Fatalf("shard list is [%s], want 0 to n-1 in order", lists[0][1])
		}
	}
}
