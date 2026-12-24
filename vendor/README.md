# Vendored crates

## cozy-chess 0.3.4

Source: crates.io `cozy-chess-0.3.4` (copied from the local cargo registry).
`cozy-chess-types` 0.2.2 remains a normal registry dependency.

Local modifications:

- `src/board/mod.rs`: split `Board::play_unchecked` into a thin wrapper plus a
  new `Board::play_unchecked_known(mv, moved, victim, is_castle)` that skips the
  two `piece_on` bitboard scans when the caller already knows the moved and
  captured piece. The engine's search passes its per-move metadata through this
  fast path. Behavior is identical; upstream tests and doc tests still apply.
- `Cargo.toml`: dropped the `[[bench]]` targets, `examples/`, `benches/` and
  the `criterion` dev-dependency so the workspace lockfile does not pull in the
  crate's benchmark dependency tree.

To diff against upstream:

    diff -ru ~/.cargo/registry/src/index.crates.io-*/cozy-chess-0.3.4/src \
         vendor/cozy-chess/src
