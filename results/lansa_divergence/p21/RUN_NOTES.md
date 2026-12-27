# LANSA-P21: how the seeds were run

- Seeds 1001 and 1002 finished on 2026-12-26 at 16:31 and 17:09, on macOS 27.2.1 (26B131, kernel 27.2.0).
- The Mac crashed at 18:17 (watchdog timeout under high load). Seed 1003 had finished three of six arms and had written no result file. Only its log remained, so it is run again from the start.
- macOS was then updated to 27.3.1 (26C91, kernel 27.3.0). Seeds 1003 to 1005 run on it, with the same code, package versions and settings.
- Check on the change of version: the first three arms of seed 1003 must give the values logged before the crash, to the three decimals in the log. If they differ, the run stops and nothing is collected.

Seed 1003 before the crash (centre probe, network, line source, pial reference):

| Arm | r_ab | r_gm40 | SSIM |
|---|---|---|---|
| A | +0.872 | +0.332 | +0.332 |
| Au | +0.908 | +0.673 | +0.453 |
| B | +0.772 | +0.479 | +0.317 |
