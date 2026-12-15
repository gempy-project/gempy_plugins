volume_mesh (alpha)
===================

.. note::

   **Alpha.** Usable, tested on synthetic models; the API may still change.

Tetrahedral volume meshes of a GemPy model, for simulation, for volumes and for
carrying properties on unstructured supports.

The mesher does not start from GemPy's surface meshes. It fills the model extent with a
background grid of cubes, each split into six tetrahedra (a Kuhn grid), and cuts that grid
along the zero sets of the fields: first the faults, then each horizon inside each fault
block. The fields are treated as piecewise linear on the grid; a root that falls within
``snap`` (a fraction of the edge) of a vertex is moved onto it, which avoids slivers. The
result is a conforming mesh in which every tetrahedron belongs to one unit and one fault
block, and whose interfaces and fault faces are shared between neighbours. Optionally,
MMG3D (through ``mmgpy``) remeshes it while keeping those faces.

Install
-------

``pip install "gempy_plugins[volume-mesh]"`` (GemPy and ``mmgpy``; ``mmgpy`` is needed only
for ``remesh=True``). ``to_pyvista`` and ``write_volume_mesh`` need ``pyvista``. The model
must be computed on the numpy backend in float64.

Use
---

.. code-block:: python

    from gempy_plugins.volume_mesh import compute_volume_mesh, to_pyvista, write_volume_mesh

    mesh = compute_volume_mesh(geo_model, cells=20_000, snap=.15, remesh=True)
    print(mesh.report)                 # quality and watertightness checks
    print(mesh.unit_volumes)           # {(stack, interval): m3}
    grid, boundary = to_pyvista(mesh)  # cell arrays unit, unit_id, block; boundary kinds
    write_volume_mesh(mesh, 'model.vtu')

``volume_mesh_from_evaluator`` reuses an evaluator from ``gp.prepare_field_evaluator``
instead of solving the model again.

Limits
------

* Models that use the engine's micro-anisotropic correction are not supported, because
  ``prepare_field_evaluator`` does not support it.
* The geometry follows the piecewise-linear fields on the background grid, so features
  smaller than about one background cell are smoothed; raise ``cells`` to resolve them.

Tutorials
---------

The GemPy documentation's gallery section "Meshes from GemPy models"
(``examples/tutorials/d_meshing`` in the ``gempy`` repository) walks through the mesher
step by step and compares its volumes with the block model of a resource estimate.
