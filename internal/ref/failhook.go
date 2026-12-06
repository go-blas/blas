package ref

// failHook is a test seam: when non-nil, failAt(site) asks it whether the
// refusal guard named site must fire as if its condition held. The MRRR
// refusals (a bisection that did not converge, a representation search that
// ran out of tries, a negative dqds eigenvalue, a tree too deep, ...) are
// conditions finite input only reaches by ill luck, and the reference has no
// way to provoke them either; the tests force each one here and assert what the
// routine then returns. It is read without synchronization: no test that sets
// it may run in parallel with another call into this package (see lqSaveHooks).
var failHook func(site string) bool

// failAt reports whether a test forces the guard named site.
func failAt(site string) bool { return failHook != nil && failHook(site) }
