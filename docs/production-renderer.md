# production renderer factory

`relgraph_render.backend.PythonProgressiveSessionBackend` constructs the same
production progressive engine used by the consumer integration. Provide an
explicit path to the native kernel built by this repository. The factory retains
formula preparation, numeric contexts/caches, proof plans, region and pixel
refinement, wave/probe scheduling and cooperative interruption. It is not a
second simplified rasterizer. Interfaces remain experimental.

```python
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import ProgressiveSessionRequest, ProgressiveSessionAdvance

backend = PythonProgressiveSessionBackend("/absolute/path/to/build/libgraphing.dylib")
session = backend.create(ProgressiveSessionRequest("x*x+y*y = 1", width=16, height=16))
snapshot = session.advance(ProgressiveSessionAdvance(128))
mask = snapshot.raster.data
session.close()
```

Build with `make shared` and install the Python package with a Python 3.14
interpreter. The shared-library suffix is platform-dependent. Standalone
construction requires `library_path`; application-specific discovery remains
in the host. No catalog, gallery, web server, UI or app packaging is included.
The internal `_engine` package is an implementation boundary, not a stable API.
The direct `ProgressiveRenderer` constructor remains available in `renderer`.

The transfer retains existing algorithms and limits. Original regression cases
compare bounded masks, counters and cancellation against the prior production
implementation, and an independent rational circle-cell oracle checks returned
classifications. These checks do not constitute a proof of the C or Python code.

Mathematical background includes Tupper's [real-valued GCD convention](https://www.dgp.toronto.edu/~mooncake/thesis/node174.html)
and [treatment of partial binary operations](https://www.dgp.toronto.edu/~mooncake/thesis/node133.html).
The reduced-rational, odd-denominator convention for negative-base powers is
stated explicitly by this implementation; these references are not a claim that
all of its domain choices follow from the thesis.
