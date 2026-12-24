---
title: The dashboard starter uses the classic console window and survives losing it
author: Redwan002117
date: 2026-12-24
branch: feat/dashboard-starter
cost: { minutes: 42, tokens: 247167 }
id: l-191cd26b
scope: repo
status: active
src: agent
touches:
  - README.md
  - SESSION_LOGS.md
  - archive/first_60_star_run/stars/K00010.01.json
  - archive/first_60_star_run/stars/K00245.03.json
  - archive/first_60_star_run/stars/K00279.02.json
  - archive/first_60_star_run/stars/K00426.01.json
  - archive/first_60_star_run/stars/K00476.01.json
  - archive/first_60_star_run/stars/K00542.02.json
  - archive/first_60_star_run/stars/K00587.01.json
  - archive/first_60_star_run/stars/K00611.01.json
---

## Decided
The double-click starter opens the classic console window, and the server ignores a lost window when it writes a log line.

## Tried and ruled out
Windows Terminal, the default window: a program on the owner's PC force-ends its console process after 10 to 20 seconds. The server lives on, but its next log line fails and the visitor gets an empty reply. An idle script showed the same, so the models are not the cause.
Passing the full path to the new window: it breaks on folder names with spaces or brackets.

## Watch out
Tests that start the server with captured output do not show this. Start it the way a user does and wait 25 seconds before asking for an analysis.
In the code: start_dashboard.cmd, say() in prototype/server.py, test_server_answers_when_its_window_is_gone.
