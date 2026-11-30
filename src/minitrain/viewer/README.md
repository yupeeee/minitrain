# Training log viewer

Open and compare training runs in a local browser dashboard.

## Example usage

Set `runtime.run_dir` in your recipe, then point the viewer at that run
or a directory containing multiple runs.

```bash
minitrain logs outputs --port 6006
```

Open the printed loopback URL. Stop the viewer with Ctrl+C.

## Compare runs

The viewer starts with all runs, metrics, and splits selected. Use the
sidebar to narrow the comparison or toggle entire lists. Run colors and split styles appear beside their checkboxes.
Each metric has one chart. A single-split metric includes its split in the
title, such as `ece/val`.

Use the **Step / Epoch** switch and drag the range handles to choose the
visible interval. Both views start at full range. The design bar controls
the theme, palette, and plots per row. Zoom into any chart with **+** or
**−**, drag to pan, and select **Reset** to restore the selected range.
**Log Y** uses a base-10 axis for positive values. **Trim Y** fits the
axis around the bulk of each trace using the interquartile range and
hides points outside the resulting view. Toggle either button again
to turn it off.

Choose an **Auto-refresh** interval or click **Refresh now** in the toolbar.
The default interval is two seconds.

## Metric logging

Step charts use successful optimizer updates. The default
`trainer.log_every: 50` records a window every 50 updates and flushes any
remaining window at epoch end. Use `log_every: 1` for update-by-update
logging or `log_every: 0` for epoch charts only. In Epoch view, **lr** shows
the last logged rate for each optimizer group. **Quantiles** shows a
per-run median and percentile bands for the step records within each
epoch, when at least two records are available. The viewer samples up to
256 records for the interior percentiles and keeps the exact extrema.

## Connect through SSH

On a cluster, start the viewer on the compute node and forward its port
from your workstation through the login node.

```bash
ssh -J user@login.example -L 6006:127.0.0.1:6006 user@compute-node
```

Then open `http://127.0.0.1:6006` on your workstation. In VS Code
Remote, forward port `6006` from the node running the viewer and open the
**Forwarded Address** in the Ports tab.
