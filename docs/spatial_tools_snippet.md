### Spatial tools

`visualisation/map_district_level_data.py` reads a boundary file with `geopandas`,
joins your table to it on `district`, and draws an interactive map with `folium`.
The repository ships no boundary file, so bring your own shapefile or GeoJSON.
