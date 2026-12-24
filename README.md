
> Open this page at [https://lbaitemple.github.io/pxt-zumo-rl/](https://lbaitemple.github.io/pxt-zumo-rl/)

## Use as Extension

This repository can be added as an **extension** in MakeCode.

* open [https://maker.makecode.com/](https://maker.makecode.com/)
* click on **New Project**
* click on **Extensions** under the gearwheel menu
* search for **https://github.com/lbaitemple/pxt-zumo-rl** and import

## Edit this project ![Build status badge](https://github.com/lbaitemple/pxt-zumo-rl/workflows/MakeCode/badge.svg)

To edit this repository in MakeCode.

* open [https://maker.makecode.com/](https://maker.makecode.com/)
* click on **Import** then click on **Import URL**
* paste **https://github.com/lbaitemple/pxt-zumo-rl** and click import

## Blocks preview

This image shows the blocks code from the last commit in master.
This image may take a few minutes to refresh.

![A rendered view of the blocks](https://github.com/lbaitemple/pxt-zumo-rl/raw/master/.github/makecode/blocks.png)

#### Metadata (used for search, rendering)

* for PXT/maker
<script src="https://makecode.com/gh-pages-embed.js"></script><script>makeCodeRender("{{ site.makecode.home_url }}", "{{ site.github.owner_name }}/{{ site.github.repository_name }}");</script>

## Experimental reinforcement learning extension (v0.1.0)

This package adds packed fixed-point actor inference for the SparkFun SAMD21
MakeCode Maker board, compact 6/10-input PPO models, reference-vector tests,
a real-board heap/timing stress test and an opt-in guarded motor adapter.
The bundled synthetic fixture cannot drive motors.

**Start here:** [RL deployment guide](docs/RL_DEPLOYMENT.md).
See [native compiler memory results](docs/native-build-results.json) and
[host tests](docs/host-test-results.txt).

## Runtime actor loading (no recompilation for each new actor)

[Runtime deployment guide](docs/RUNTIME_LOADING.md) · [Browser model loader](loader/)

Add the USB-UART loader block to the SAMD21 project once. Use a 3.3 V TTL
USB-to-UART adapter on D0/D1, not the native HF2 USB console. Load NPZ or RLW
files in the browser; model replacement is verified and stays in RAM until reset.
