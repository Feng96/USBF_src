# Read the local generation output

The example returns one GeoParquet row per input building. Both geometry columns use EPSG:4326. Areas are computed in square metres in EPSG:5070.

| Field | Meaning |
|---|---|
| `key`, `source`, `id` | Input identifier and inherited GBA contributor information |
| `original_geometry`, `gba_geometry` | Original GBA polygon; both columns contain the same geometry |
| `geometry` | Final footprint |
| `modification_type` | Addition, removal, addition and removal, courtyard opening, or unchanged |
| `added_area_m2`, `removed_area_m2` | Areas of the differences between the original and final polygons |
| `holes_before`, `holes_after` | Interior ring counts |
| `height` | Inherited height, when supplied |
| `height_valid_fraction`, `height_missing`, `height_incomplete` | Height coverage used by the refinement rules |

The [national archive](https://source.coop/opengeos/us-buildings/archived/2026-10-27) documents the fields and coverage of the distributed national product.
