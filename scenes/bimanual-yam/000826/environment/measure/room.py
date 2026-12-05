"""Measured room layout of episode 000826 in the station frame (metres).  Each number carries how it was obtained;
the scripts next to this file reproduce the measured ones."""
import numpy as np

FLOOR_Z = -0.65                 # +-0.05: 0.5 m carpet tiles fit the head view at this height; the wall's foot seen from the
                                # right wrist (frame 521) lands on it; door hardware heights agree
CEILING_Z = 2.00                # assumed 2.65 m room height (no view shows the ceiling)
TILE = 0.5                      # m, carpet tile
TILE_YAW_DEG = 56.0             # direction of one family of tile edges (the grey wall is parallel to it)
TILE_ORIGIN = (1.3002, -0.3558)  # a tile corner: the vertex of the orange tile beyond the far edge (head pixel 368, 62)
WALL_CORNER = (2.05, 0.07)      # where the white wall meets the dark grey wall
WHITE_WALL_DEG = 110.0          # direction of the white wall from the corner (parallel to the parked trolley)
GREY_WALL_DEG = -124.0          # direction of the dark grey wall from the corner


def unit(deg):
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


def room_polygon():
    """Counter-clockwise floor outline: two measured walls, the rest a neutral shell no camera sees."""
    c = np.array(WALL_CORNER)
    a = c + 3.5 * unit(WHITE_WALL_DEG)
    b = c + 3.5 * unit(GREY_WALL_DEG)
    return np.array([c, a, [-2.6, a[1]], [-2.6, b[1]], b])


# Carpet tiles read off the tile grid drawn over the floor in the head view and right wrist frames 243, 60, 486:
# (i, j) = tile index along the two edge directions from TILE_ORIGIN.  Everything else: light grey (seen or not).
TILES_ORANGE = [(0, -1), (-2, 0), (0, 2)]
TILES_DARK = [(1, 0), (1, -1), (2, 0), (2, 1), (2, -1), (-2, -1), (-3, -1), (-3, 0), (-2, -2)]

# Dark grey wall: t = metres along the wall from the corner, z = station height.  Rays of left wrist frame 0 and
# right wrist frame 521 intersected with the wall plane (they agree to ~5 cm).
DOOR_FRAME_T = (0.65, 1.66)       # outer edges; the right one is assumed (0.9 m leaf), no view shows it
DOOR_LEAF_T = (0.70, 1.60)
DOOR_TOP_Z = FLOOR_Z + 2.10       # assumed, above every view
LEVER = dict(t=(0.75, 0.89), z=0.31)
KEYHOLE = dict(t=0.78, z=0.235)
VISION_STRIP = dict(t=(0.90, 1.00), z=(0.22, 1.25))     # bright narrow glazing beside the lever; top assumed
SIGN = dict(t=(0.46, 0.54), z=(0.265, 0.345))              # white notice with a red foot
CARD_READER = dict(t=(0.45, 0.515), z=(0.39, 0.495))
# White wall: s = metres along the wall from the corner.
SOCKET = dict(s=0.34, z=-0.23, size=0.086)

# Platform trolley: deck corners on the table side from right wrist frame 243 (deck top assumed 0.19 m above the
# floor; that makes the deck 0.86 m long, a standard 0.9 x 0.6 m deck), its near edge also fits the head view (3 px).
TROLLEY = dict(near_left=(1.10, 1.035), near_right=(1.37, 0.23), length=0.90, width=0.60, deck_top_z=-0.46,
               deck_thickness=0.05, handle_top_z=0.18, shift_to_table=0.04)
# White cable: head-view pixels put on the deck and on the floor.
CABLE = [(1.56, 0.62, -0.20), (1.50, 0.60, -0.455), (1.363, 0.644, -0.455), (1.262, 0.62, -0.458), (1.262, 0.632, -0.635),
         (1.219, 0.599, -0.645), (1.165, 0.505, -0.645), (0.95, 0.35, -0.645)]
PAPER_ON_FLOOR = (1.06, 1.04)     # small white sheet beside the trolley (wrist frames; +-10 cm)

# Edge of the grey panel over the near right corner.  Its line in the head view is measured; its depth is not:
# triangulated with right wrist frames 680 / 690 / 700 it came out 0.1-0.6 m above the table, ((0.0, -0.262,
# 0.610), (0.75, -0.916, 0.090)), but a board there hides the right arm, and in the recording the arm passes in
# front of the panel (head frames 0 and 164) while the panel hides the table.  So the edge is put on the same
# head-camera rays 1 cm above the table top: behind the arm, in front of the table.  Which way the panel extends
# from the edge is not measured: modelled as a flat board continuing sideways (away from the table) from it.
PANEL_EDGE = ((-0.073, -0.439, 0.010), (0.823, -0.991, 0.010))
PANEL_WIDTH = 0.6
PANEL_THICKNESS = 0.02

# Table and rail
TABLE_THICKNESS = 0.025           # assumed (edge is ~5 px in the wrist views)
TABLE_NEAR_EDGE_X = -0.10         # assumed: hidden under the rail
LEG = dict(size=0.04, inset=0.04)  # assumed: no view shows the legs
RAIL = dict(x=(-0.10, 0.055), y=(-0.63, 0.29), top_z=-0.003)   # far edge = the dark edge in the head view; rest assumed

# Ceiling lights: the head camera sees the mirror image of one fitting in the table at (x 0.35, y 0.15), which puts
# it at about (1.0, 1.0) on the ceiling (a broad bluish glow around px 90, 265 with the fitting's louvres in it); the others are assumed copies on a 2.4 m grid.  Shadows of the arms are
# faint (10-20 %) and soft, falling towards the near side.
LIGHTS = [(1.0, 1.0), (1.0, -1.4), (-1.4, 1.0), (-1.4, -1.4)]
LIGHT_SIZE = (1.2, 0.6)

# Texture extents (x0, x1, y0, y1) in the station frame; image rows run from x1 down to x0, columns from y1 down to y0.
TABLE_TEXTURE_EXTENT = (-0.15, 0.75, -0.65, 0.31)
FLOOR_TEXTURE_EXTENT = (-3.0, 3.0, -3.5, 4.0)

# Albedos (linear RGB).  The table's is the mean colour of the head-view mosaic scaled to a reflectance of 0.6 (pale
# laminate, assumed); the lights are then fitted so that the head-camera render reproduces the recorded brightness.
TABLE_REFLECTANCE = 0.60
CARPET_LIGHT = (0.075, 0.085, 0.088)     # fitted to the head view (carpet is dark: 4-9 % reflectance)
CARPET_DARK = (0.035, 0.040, 0.042)
CARPET_ORANGE = (0.22, 0.105, 0.022)
