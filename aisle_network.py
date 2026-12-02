"""Reconstruct walking centrelines from the deposited level-one SVG and support table."""
import ast
import gzip
import re
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from analysis import ROOT, SOURCE

DEPOT = 'CC-08'


def read_network():
    nav = pd.read_csv(SOURCE / 'Support_Points_Navigation.csv', sep=';')
    supports = {r.labels: tuple(map(int, ast.literal_eval(r.points_specified)[:2]))
                for r in nav.itertuples()}
    drawing = ROOT / 'routing_layout' / 'Layout_Z1.0.svg'
    if drawing.is_file():
        svg = ET.parse(drawing)
    else:
        with gzip.open(str(drawing)+'.gz', 'rb') as src:
            svg = ET.parse(src)
    lines = []
    for group in svg.iter():
        if group.attrib.get('id', '').startswith('line2d_'):
            p = next(iter(group))
            if 'stroke-dasharray' in p.attrib.get('style', ''):
                coords = re.findall(r'[ML]\s*([-0-9.]+)\s+([-0-9.]+)', p.attrib['d'])
                lines.append([tuple(map(float, c)) for c in coords])
    # Independent registration along the two plot axes; the SVG uses unequal aspect scales.
    plot_xy = sorted({q for line in lines for q in line})
    x = sorted({q[0] for q in plot_xy})
    y = sorted({q[1] for q in plot_xy}, reverse=True)
    by_x = dict(zip(x, sorted({p[0] for p in supports.values()}), strict=True))
    by_y = dict(zip(y, sorted({p[1] for p in supports.values()}), strict=True))
    markers = [(float(m.get('x')), float(m.get('y'))) for m in svg.iter()
               if m.tag.endswith('}use') and 'fill: #008080' in m.get('style', '')]
    assert len(markers)==1 and (by_x[markers[0][0]], by_y[markers[0][1]]) == supports[DEPOT]
    lines = [[(by_x[a], by_y[b]) for a, b in line] for line in lines]
    assert set(supports.values()) == {p for line in lines for p in line}
    segments = [tuple(sorted([a,b])) for line in lines for a,b in pairwise(line)]
    rack = pd.read_csv(SOURCE / 'Storage_Location.csv').query('z <= 2')
    shelf_points = sorted(set(zip(rack.x, rack.y)))
    rows = sorted({(a[1], a[0], b[0]) for a,b in segments if a[1] == b[1]})
    access = {}
    for a,b in shelf_points:
        candidates = sorted((abs(yy-b), yy) for yy,lo,hi in rows if lo <= a <= hi)
        assert candidates and (len(candidates)==1 or candidates[0][0] < candidates[1][0])
        access[(a,b)] = (a, candidates[0][1])
    nodes = sorted(set(supports.values()) | set(access.values()))
    idx = {p:i for i,p in enumerate(nodes)}
    edges = []
    for a,b in segments:
        section = [p for p in nodes if a[0] <= p[0] <= b[0] and a[1] <= p[1] <= b[1]]
        edges.extend(pairwise(section))
    # Every centreline link must clear the interior of every 15 x 30 lower-level rack
    # rectangle specified in the source plotting notebook.
    rack_xy = np.array(shelf_points)
    for a,b in edges:
        overlap = ((a[0] < rack_xy[:,0]+7.5) & (b[0] > rack_xy[:,0]-7.5) &
                   (a[1] < rack_xy[:,1]+15) & (b[1] > rack_xy[:,1]-15))
        if overlap.any():
            raise ValueError(f'Centreline intersects rack interior: {a}, {b}')
    endpoints = [(idx[a],idx[b]) for a,b in edges]
    source,target = np.array(endpoints).T
    dx,dy = np.abs(np.array([a for a,b in edges])-np.array([b for a,b in edges])).T
    def distances(weights):
        graph=csr_matrix((weights,(source,target)),shape=(len(nodes),len(nodes)))
        return dijkstra(graph,directed=False)
    h, v = distances(dx), distances(dy)
    total = distances(dx+dy)
    assert np.isfinite(total).all()
    # Equality proves a single shortest path achieves both component minima for every pair.
    assert np.array_equal(h+v, total)
    for alpha in (0.25, 0.5, 1.5, 2., 4.):
        assert np.array_equal(alpha*h+v, distances(alpha*dx+dy))
    return supports, access, idx, edges, h, v, segments
