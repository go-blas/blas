// Maintenance tools, a module of their own so that the library keeps its
// coverage gate and its go list ./... free of them. Run from this directory with
// -root ../.. (the repository root).
module github.com/go-blas/blas/internal/cmd

go 1.27.2

tool (
	github.com/go-fleettools/fleettools/cmd/covblocks
	golang.org/x/vuln/cmd/govulncheck
)

require (
	github.com/go-fleettools/fleettools v0.27.0 // indirect
	golang.org/x/mod v0.42.0 // indirect
	golang.org/x/sync v0.24.0 // indirect
	golang.org/x/sys v0.49.0 // indirect
	golang.org/x/telemetry v0.0.0-20261010193011-f71dc92da45e // indirect
	golang.org/x/tools v0.52.0 // indirect
	golang.org/x/vuln v1.9.0 // indirect
)
