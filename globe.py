import math  # cos, sin and pi for the rotations and the map lookup
import cv2  # remap gives me smooth (bilinear) sampling of the world map
import numpy as np  # numpy does the math on every pixel at once, no slow loops

# the light comes from the top left and a bit toward me, it stays fixed on the screen while the globe turns
LIGHT = np.array([-0.45, -0.45, 0.77])
LIGHT = LIGHT / np.linalg.norm(LIGHT)  # unit length, so the dot product below is a clean brightness between 0 and 1
AMBIENT = 0.35  # minimum brightness, so the dark side is dim but never pure black


def make_grid(size):
    ys, xs = np.mgrid[0:size, 0:size]  # the y and x position of every pixel in a size by size image
    nx = (xs - size / 2) / (size / 2)  # shift x so the center is 0 and scale so the circle's edge is -1 or 1
    ny = (ys - size / 2) / (size / 2)  # same for y
    inside = nx**2 + ny**2 <= 1  # mask of the pixels inside the circle (x² + y² <= 1)
    nz = np.sqrt(np.clip(1 - nx**2 - ny**2, 0, None))  # how far each point sticks out toward me, from x² + y² + z² = 1 (clip avoids negatives outside the circle)
    light = nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]  # dot product of each surface direction with the light, the more it faces the light the brighter
    shade = np.where(inside, AMBIENT + (1 - AMBIENT) * np.clip(light, 0, 1), 0).astype(np.float32)  # brightness per pixel, 0 outside the circle
    return nx, ny, nz, inside, shade  # computed once, because none of this changes between frames


def render_globe(texture, grid, yaw, pitch=0.0):
    nx, ny, nz, inside, shade = grid  # unpack what make_grid prepared
    th, tw, _ = texture.shape  # height and width of the flat world map

    cp, sp = math.cos(pitch), math.sin(pitch)  # tilt: rotation around the horizontal axis (nodding the globe)
    y1 = ny * cp + nz * sp  # y after the tilt
    z1 = -ny * sp + nz * cp  # z after the tilt

    cyaw, syaw = math.cos(yaw), math.sin(yaw)  # spin: rotation around the globe's own vertical axis
    x = nx * cyaw + z1 * syaw  # x after the spin
    z = -nx * syaw + z1 * cyaw  # z after the spin (y stays the same)

    lon = np.arctan2(x, z)  # longitude of every pixel, the angle around the globe
    lat = np.arcsin(np.clip(y1, -1, 1))  # latitude of every pixel, the angle up or down

    map_x = ((lon / (2 * math.pi) + 0.5) * (tw - 1)).astype(np.float32)  # longitude as a column position on the flat map
    map_y = ((lat / math.pi + 0.5) * (th - 1)).astype(np.float32)  # latitude as a row position on the flat map

    out = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)  # look up every pixel at once, blending the 4 nearest map pixels so it looks smooth
    out = (out * shade[..., None]).astype(np.uint8)  # multiply by the brightness so the sphere looks round (the outside is 0 so it turns black)
    return out


def paste_circle(frame, img, mask, cx, cy):
    h, w = frame.shape[:2]  # the frame's height and width
    d = img.shape[0]  # the globe image is a square, so its height is its diameter
    x0 = cx - d // 2  # where the globe's left edge would be on the frame, can be negative
    y0 = cy - d // 2  # same for the top edge
    fx0, fy0 = max(x0, 0), max(y0, 0)  # the visible part on the frame starts here
    fx1, fy1 = min(x0 + d, w), min(y0 + d, h)  # and ends here
    if fx1 <= fx0 or fy1 <= fy0:
        return  # completely off the screen, nothing to draw
    sx0, sy0 = fx0 - x0, fy0 - y0  # the matching start inside the globe image
    sx1, sy1 = sx0 + (fx1 - fx0), sy0 + (fy1 - fy0)  # and the matching end
    region = frame[fy0:fy1, fx0:fx1]  # the piece of the frame to paint on (a view, so changes go straight into the frame)
    m = mask[sy0:sy1, sx0:sx1]  # the matching piece of the circle mask
    region[m] = img[sy0:sy1, sx0:sx1][m]  # copy only the circle pixels
