@AGENTS.md

## Notes for Claude Code

- AGENTS.md is the project guide for every coding agent. Put shared guidance there, not
  here, so the two files never disagree.
- `next dev` rewrites the block between `BEGIN:nextjs-agent-rules` and
  `END:nextjs-agent-rules` in AGENTS.md. Leave that block as it is.
- To see a change working, run `npm run build`, then `npm run dev`. The simulation needs
  a browser with WebGL2 and OffscreenCanvas, so a successful build doesn't prove the
  physics works.
