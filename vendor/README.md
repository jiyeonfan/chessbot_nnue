# Vendored crates

## cozy-chess 0.3.4

Source: crates.io `cozy-chess-0.3.4` (unmodified upstream sources, copied from
the local cargo registry). `cozy-chess-types` 0.2.2 remains a normal registry
dependency.

Local modifications (search for "chessbot" in the sources):

- `src/board/mod.rs`: split `Board::play_unchecked` into a thin wrapper plus a
  new `Board::play_unchecked_known(mv, moved, victim, is_castle)` that skips the
  two `piece_on` bitboard scans when the caller already knows the moved and
  captured piece. The engine's search passes its per-move metadata through this
  fast path. Behavior is identical; upstream tests and doc tests still apply.

To diff against upstream:

    diff -ru ~/.cargo/registry/src/index.crates.io-*/cozy-chess-0.3.4/src \
         vendor/cozy-chess/src
