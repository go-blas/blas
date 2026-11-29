package main

import (
	"os"
	"path/filepath"
	"testing"
)

// TestMutatePhases builds a tiny module whose guard is killed by an assertion
// in the fast test and by a panic in another test: the fast phase must decide
// "killed", and without it the full run says "panic".
func TestMutatePhases(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", "module example.com/g\n\ngo 1.21\n")
	const goSrc = "package g\n\nfunc F(i int) int {\n\tif i < 0 { // guard\n\t\treturn -1\n\t}\n\treturn i\n}\n"
	write("g.go", goSrc)
	write("g_test.go", "package g\n\nimport \"testing\"\n\nfunc TestFast(t *testing.T) {\n\tif F(-5) != -1 {\n\t\tt.Error(\"bad\")\n\t}\n}\n\nfunc TestOther(t *testing.T) {\n\tif F(-5) != -1 {\n\t\tpanic(\"boom\")\n\t}\n}\n")
	oldPkgs, oldRun, oldFast, oldShort := testPkgs, testRun, testFast, testShort
	defer func() { testPkgs, testRun, testFast, testShort = oldPkgs, oldRun, oldFast, oldShort }()
	testPkgs, testRun, testShort = "./...", "", false

	testFast = "TestFast"
	if v, _ := mutate(dir, guard{"g.go", 3}); v != "killed" {
		t.Errorf("two phases: %s, want killed", v)
	}
	testFast = ""
	if v, _ := mutate(dir, guard{"g.go", 3}); v != "panic" {
		t.Errorf("full run only: %s, want panic", v)
	}
	src, _ := os.ReadFile(filepath.Join(dir, "g.go"))
	if string(src) != goSrc {
		t.Errorf("the source was not restored:\n%s", src)
	}
}

func TestFastKilled(t *testing.T) {
	for _, c := range []struct {
		name   string
		out    string
		passed bool
		want   bool
	}{
		{"assertion", "--- FAIL: TestX (0.00s)\nFAIL\n", false, true},
		{"passed", "--- FAIL: TestX\n", true, false},
		{"no failure line", "FAIL\n", false, false},
		{"build failed", "--- FAIL: TestX\n[build failed]\n", false, false},
		{"setup failed", "--- FAIL: TestX\n[setup failed]\n", false, false},
		{"panic inside", "--- FAIL: TestX\n\npanic: boom\n", false, false},
		{"panic first", "panic: boom\n--- FAIL: TestX\n", false, false},
		{"fatal", "--- FAIL: TestX\nfatal error: out of memory\n", false, false},
	} {
		if got := fastKilled(c.out, c.passed); got != c.want {
			t.Errorf("%s: fastKilled = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestDisable(t *testing.T) {
	got, ok := disable("\tif a < 0 { // guard")
	if !ok || got != "\tif (a < 0) && false {" {
		t.Errorf("if: %q %v", got, ok)
	}
	got, ok = disable("\tcase n < 0: // guard")
	if !ok || got != "\tcase (n < 0) && false:" {
		t.Errorf("case: %q %v", got, ok)
	}
	if _, ok := disable("x := 1 // guard"); ok {
		t.Error("a non-guard line was disabled")
	}
}
