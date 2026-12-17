"""Static geometry previews for the standalone serial layout studies."""

import xml.etree.ElementTree as ET


def write_grid(path, points, cells, levels, widths, inside=None):
    import h5py

    root = ET.Element("Xdmf", Version="3.0")
    grid = ET.SubElement(
        ET.SubElement(root, "Domain"), "Grid", Name="Layout", GridType="Uniform"
    )
    with h5py.File(path.with_suffix(".h5"), "w") as archive:

        def dataset(parent, name, values, dtype):
            data = archive.create_dataset(name, data=values, dtype=dtype)
            item = ET.SubElement(
                parent,
                "DataItem",
                Format="HDF",
                Dimensions=" ".join(map(str, data.shape)),
                NumberType="Float" if dtype == "f8" else "Int",
                Precision=str(data.dtype.itemsize),
            )
            item.text = f"{path.stem}.h5:/{name}"

        dataset(
            ET.SubElement(
                grid,
                "Topology",
                TopologyType="Quadrilateral",
                NumberOfElements=str(len(cells)),
            ),
            "connectivity",
            cells,
            "i8",
        )
        dataset(
            ET.SubElement(grid, "Geometry", GeometryType="XYZ"), "points", points, "f8"
        )
        for name, values, dtype in (
            ("refinement_level", levels, "i4"),
            ("cell_width", widths, "f8"),
            ("inside_sphere", inside, "i4"),
        ):
            if values is not None:
                dataset(
                    ET.SubElement(
                        grid,
                        "Attribute",
                        Name=name,
                        Center="Cell",
                        AttributeType="Scalar",
                    ),
                    name,
                    values,
                    dtype,
                )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
