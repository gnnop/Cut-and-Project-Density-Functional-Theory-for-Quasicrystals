# refenece Fib14a figure 1.ipynb
# use ~/Local/Anaconda3/bin/python3

import numpy as np

import matplotlib
import matplotlib.pyplot as plt

#
#  1. Fibonacci word
#

# Thomas' convention (following 'fibonacci word' from wikipedia):
# use composition rule:
# word[0] = 'S', word[1] = 'SR'
# word[n] = word[n-1] + word[n-2] for n > 1
# obeys substitution rule: start 'S', substitute { 'R'->'S', 'S'->'SR' } for each letter, iterate!
# conserves LEFT edge (QC pattern at origin!)

def fibonacci_word_T(iteration):
    if iteration == 0:
        return 'S'
    if iteration == 1:
        return 'SR'
    return fibonacci_word_T(iteration-1) + fibonacci_word_T(iteration-2)

# print first few words
for n in range(10):
    print(f'{n}: {fibonacci_word_T(n)}')

def finonacci_count(word):
    Ss = word.count('S')
    Rs = word.count('R')
    print(f'#S={Ss}, #R={Rs}, #S/#R={Ss/Rs}')

# letter ratios approach golden ratio
finonacci_count(fibonacci_word_T(23))

# the lattice spacings of the quasicrystal are given by the letters of the fibonnaci word
# hence, the coordinates are the partial sums of R and S segments

def fibonacci_lattice(word):
    # use integer sums to avoid rounding errors
    R, S = 0, 0
    lattice = [ (R,S) ]
    for letter in word:
        if letter=='S': S+=1
        if letter=='R': R+=1
        # collect partial sums
        lattice.append((R,S))
    return np.array(lattice)

# golden ratio φ = (1+np.sqrt(5))/2
# slope = 1/φ -> Θ = atan(1/φ)
# long cut-line segment = a * cos(Θ)
# short cut-line segment  = a * sin(Θ)

φ = (1+np.sqrt(5.))/2.
Θ = np.atan(1/φ)

print(f'φ={φ}, Θ={Θ/np.pi*180}deg')


# 
#  2. Plot Higher space Red-Blue tiling
#

# two-sided sequence

φ = (1+np.sqrt(5.))/2.
Θ = np.atan(1/φ)

N = 6
size = 8

FL_Right = fibonacci_lattice( fibonacci_word_T(N) )               # forward on cut line
FL_Left = -fibonacci_lattice( fibonacci_word_T(N)[::-1] )[::-1]   # backwards on cut line
FL = np.vstack([ FL_Left[:-1], FL_Right ])                        # concatenate, don't duplicate origin


fig, ax = plt.subplots(1,1, figsize=(10,10))

# red tile
for x in np.arange(-5,7):
    for y in np.floor(x/φ) + np.arange(-7,8):
        ax.add_patch(
            matplotlib.patches.Rectangle(
                (x,y), np.sin(Θ), np.sin(Θ), angle=np.degrees(Θ)-180, fc='red', ec='k', lw=0.5, alpha=0.1) )
        ax.add_patch(
            matplotlib.patches.Rectangle(
                (x,y), np.cos(Θ), np.cos(Θ), angle=np.degrees(Θ)-270, fc='blue', ec='k', lw=0.5, alpha=0.1) )

# torus unit cell
ax.add_patch(
    matplotlib.patches.Rectangle(
        (0,0), 1, 1, lw=1, fc='none', ec='black', alpha=1) )

# ax.add_patch(
#     matplotlib.patches.Rectangle(
#         (-(np.sin(Θ)+np.cos(Θ))*np.cos(Θ)-1,-(np.sin(Θ)+np.cos(Θ))*np.sin(Θ)-1), 
#         1, 1, lw=1, fc='none', ec='blue', alpha=1) )

# cut line and arc boundaries
X = np.array([-6,6])
ax.plot(X, X/φ, 'k', dashes=(15,5,1,5), lw=0.75, zorder=0)
ax.plot(X, (X-1)/φ, 'gray', dashes=(10,3), lw=1., zorder=0)
ax.plot(X, 1+X/φ, 'gray', dashes=(10,3), lw=1., zorder=0)

# X = np.array([-6,8])
# ax.plot(X-(np.sin(Θ)+np.cos(Θ))*np.cos(Θ)-1, X/φ-(np.sin(Θ)+np.cos(Θ))*np.sin(Θ), 'blue', dashes=(10,3), lw=1., zorder=0)
# ax.plot(X-(np.sin(Θ)+np.cos(Θ))*np.cos(Θ)-1, X/φ-2*(np.sin(Θ)+np.cos(Θ))*np.cos(Θ), 'blue', dashes=(10,3), lw=1., zorder=0)

# grid lines
for m in np.arange(-3,6):
    ax.axhline(y=m, c='gray', dashes=(10,5), lw=0.1, zorder=0)
    ax.axvline(x=m, c='gray', dashes=(10,5), lw=0.1, zorder=0)

# arrows

# red
# ax.annotate(
#     '', xytext= 0.075*np.array([1,1/φ]), xy=4.9*np.array([1,1/φ]),
#     arrowprops=dict(facecolor='red', ec='none', alpha=.5, width=3, headwidth=15, headlength=15, shrink=0),
#     zorder=1)

# blue
# ax.annotate(
#     '', xytext=-0.075*np.array([1,1/φ]), xy=-3.7*np.array([1,1/φ]),
#     arrowprops=dict(facecolor='blue', ec='none', alpha=.3, width=3, headwidth=15, headlength=15, shrink=0),
#     zorder=1)

# lattice points
Z = np.array([S*np.cos(Θ)+R*np.sin(Θ) for R,S in FL])
X = Z * np.cos(Θ)
Y = Z * np.sin(Θ)

# colors
norm = matplotlib.colors.Normalize(vmin=np.min(Z), vmax=np.max(Z))
C = matplotlib.colormaps['nipy_spectral'](norm(Z))

# arc in torus unit cell
for x in np.arange(-5,6):
    for y in np.floor(x/φ) + np.arange(-5,7):
        ax.scatter(np.mod(X,1)+x,np.mod(Y,1)+y, marker='o', s=size, c=C, ec='none', lw=.5, zorder=2)
        
ax.scatter(X,Y, marker='o', s=60, fc=C, ec='k', lw=.5, zorder=2)

# the two possible points around the quasi-inversion center
# ax.scatter(
#     [-np.sin(Θ)*np.cos(Θ), -np.cos(Θ)**2],
#     [-np.sin(Θ)**2, -np.sin(Θ)*np.cos(Θ)], marker='s', s=120, fc='none', ec='red', lw=1, zorder=2)

# mark the quasi-inversion center
ax.scatter(
    [(-np.sin(Θ)*np.cos(Θ) -np.cos(Θ)**2)/2],
    [(-np.sin(Θ)**2 -np.sin(Θ)*np.cos(Θ))/2], marker='o', s=60, c='w', lw=1, zorder=2)
# asterisk inside the white marker
ax.scatter(
    [(-np.sin(Θ)*np.cos(Θ) -np.cos(Θ)**2)/2],
    [(-np.sin(Θ)**2 -np.sin(Θ)*np.cos(Θ))/2], marker=(6,2,0), s=30, c='k', lw=.7, zorder=3)

# label the cut line: centered on the line in the blue tile right of the unit cell frame,
# i.e. halfway between the atoms at z = a+b and z = a+2b; the box (tile color) interrupts the line
z_label = np.sin(Θ) + 1.5*np.cos(Θ)
ax.text(z_label*np.cos(Θ), z_label*np.sin(Θ), r'$\mathrm{\mathbb{L}}$', ha='center', va='center', size=20,
        bbox=dict(boxstyle='square,pad=0.17', fc=(.9,.9,1.), ec='none'), zorder=1.5)

ax.set_xlim(-3.9,5.045) ; ax.set_ylim(-2.43,3.15)
ax.set_axis_off()
ax.set_aspect(1)

fig.tight_layout()
fig.savefig('Fig1b.pdf')


#
#  3. Plot Construction schema
#

# construction scheme

φ = (1+np.sqrt(5.))/2.
Θ = np.atan(1/φ)

Φ = np.array([1,1/φ])/np.linalg.norm([1,1/φ])     # cut line slope unit vector
Ψ = np.array([-1/φ,1])/np.linalg.norm([-1/φ,1])   # unit vector perpendicular to cut line slope
nx = np.array([1,0])                              # x unit vector
ny = np.array([0,1])                              # y unit vector

N = 6
size = 80

FL_Right = fibonacci_lattice( fibonacci_word_T(N) )               # forward on cut line
FL_Left = -fibonacci_lattice( fibonacci_word_T(N)[::-1] )[::-1]   # backwards on cut line

FL = np.vstack([ FL_Left[:-1], FL_Right ])                        # concatenate, don't duplicate origin


fig, ax = plt.subplots(1,1, figsize=(10,0.75))

# colors
norm = matplotlib.colors.Normalize(vmin=np.min(Z), vmax=np.max(Z))
C = matplotlib.colormaps['nipy_spectral'](norm(Z))

# plot z axis and colored atoms for whole two-sided fibonacci sequence
ax.axhline(y=1.1, color='k', lw=0.5)
ax.scatter(0.25+Z/20,1.1+ np.zeros_like(Z), marker='o', s=size, c=C, ec='k', lw=.5, zorder=3)
# begin of non-negative branch (right-going) and of inverted branch (left-going);
# the vertical marker lines are drawn further below, together with the branch arrows
idx = np.argmax(np.isclose(Z, 0))
x_right = 0.25                  # begin of non-negative branch of the fibonacci sequence
x_left = 0.25 + Z[idx-2]/20     # begin of inverted branch of the fibonacci sequence
# annotate the steps between atoms
for z,zn in zip(Z, Z[1:]):
    letter = "S" 
    if (zn-z) > (np.cos(Θ)+np.sin(Θ))/2:
        letter = "S"
        color = "blue"
    else:
        letter = "R"
        color = "red"
    if np.isclose(z, 0.0) | (z > 0) & (z < 1) :
        arrow_width = 3
        arrow_headwidth = 7
    else:
        arrow_width = 1
        arrow_headwidth = 5
    # 'R' and 'S' labels below atoms
    ax.text(0.25+((z+zn)/2)/20, 1.06, letter, ha='center', va='top')
    # step arrows above atoms
    ax.annotate('', xytext=(0.25+0.002+z/20, 1.15), xy=(0.25-0.002+zn/20, 1.15),
     arrowprops=dict(facecolor=color, ec='none', alpha=.6, width=arrow_width, headwidth=arrow_headwidth, headlength=5, shrink=0),
     zorder=1)
ax.set_axis_off()

# Freeze the data limits (autoscaled from the atoms) before the layout is computed,
# so the additional elements below do not alter the original panel.
ax.set_xlim(ax.get_xlim()) ; ax.set_ylim(ax.get_ylim())
fig.tight_layout()

# --- additional elements (cf. FibFig1alt.pdf) --------------------------------
# Keep the layout of the original panel, so that atoms, letters and step arrows
# keep exactly their size; then enlarge the canvas (same axes size/position in
# inches) to make room for the annotations above and below the atom chain.
fig_w, fig_h = fig.get_size_inches()
pos = ax.get_position()
pad_top, pad_bottom = 0.5, 0.5                                   # inches
fig.set_size_inches(fig_w, fig_h + pad_top + pad_bottom)
H = fig_h + pad_top + pad_bottom
ax.set_position([pos.x0, (pos.y0*fig_h + pad_bottom)/H, pos.width, pos.height*fig_h/H])

# data units per point, so offsets can be specified in points
(x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
dx_pt = (x1 - x0) / (pos.width * fig_w * 72)
dy_pt = (y1 - y0) / (pos.height * fig_h * 72)

y_atoms = 1.1
y_branch = y_atoms - 21.6*dy_pt       # level of the branch-direction arrows
L_branch = 47.5*dx_pt                 # length of the branch-direction arrows
head = dict(arrowstyle='-|>,head_length=0.36,head_width=0.15', color='k', lw=0,
            shrinkA=0, shrinkB=0)

lw_branch = 0.5

def branch_marker(x, direction, dashes=None):
    # one open polyline: vertical marker line (top of axes -> below the letters),
    # corner, horizontal segment; closed off by a solid arrowhead
    x_end = x + direction*L_branch
    xs = [x, x, x_end - direction*3*dx_pt]          # stop inside the arrowhead
    ys = [y1, y_branch, y_branch]
    style = dict(color='k', lw=lw_branch, clip_on=False, zorder=1,
                 solid_joinstyle='miter', solid_capstyle='butt',
                 dash_joinstyle='miter', dash_capstyle='butt')
    if dashes is None:
        ax.plot(xs, ys, ls='-', **style)
    else:
        # shift the dash pattern so the corner falls into the middle of a dash
        # (dash lengths are in units of the line width)
        on, off = dashes
        L_vert = (y1 - y_branch)/dy_pt/lw_branch
        offset = (on/2 - L_vert) % (on + off)
        ax.plot(xs, ys, ls=(offset, (on, off)), **style)
    ax.annotate('', xy=(x_end, y_branch), xytext=(x_end - direction*3.6*dx_pt, y_branch),
                arrowprops=head, annotation_clip=False)

# non-negative branch (right-going) and inverted branch (left-going)
branch_marker(x_right, +1)
branch_marker(x_left, -1, dashes=(4, 3))        # same dash pattern as before

# quasi-inversion center (midpoint between the two branch origins)
x_inv = (x_right + x_left)/2
ax.scatter([x_inv], [y_atoms], marker='o', s=40, c='w', ec='k', lw=.5, zorder=4)
ax.scatter([x_inv], [y_atoms], marker=(6,2,0), s=20, c='k', lw=.6, zorder=5)    # asterisk inside

# dotted curved double arrow above the quasi-inversion center (inversion)
y_inv_arrow = y_atoms + 23.2*dy_pt
half_chord, rad = 25.6, 0.19                         # points, curvature (arc3)
# dotted arc (shortened at both ends to leave room for the solid heads)
ax.annotate('', xy=(x_inv + half_chord*dx_pt, y_inv_arrow), xytext=(x_inv - half_chord*dx_pt, y_inv_arrow),
            arrowprops=dict(arrowstyle='-', color='k', lw=1.0, ls=(0, (1, 1)),
                            connectionstyle=f'arc3,rad=-{rad}', shrinkA=3.5, shrinkB=3.5),
            annotation_clip=False)
# solid heads, aligned with the arc tangent at its ends
t = np.array([half_chord, -rad*2*half_chord])        # end tangent (points), right end
t /= np.linalg.norm(t)
for s in (+1, -1):
    tip = np.array([x_inv + s*half_chord*dx_pt, y_inv_arrow])
    base = tip - 4.5*np.array([s*t[0]*dx_pt, t[1]*dy_pt])
    ax.annotate('', xy=tip, xytext=base, annotation_clip=False,
                arrowprops=dict(arrowstyle='-|>,head_length=0.45,head_width=0.2', color='k',
                                lw=0, shrinkA=0, shrinkB=0))

fig.savefig('Fig1a.pdf')


# helper for dashed arrow
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.transforms import IdentityTransform

def dashed_arrow(ax, start, end, shrink=0.04, color='blue', alpha=0.3, width=5, headwidth=15, headlength=20):
    if not 0 <= shrink < 0.5:
        raise ValueError("shrink must be between 0 and 0.5")

    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end - start
    start, end = start + shrink * delta, end - shrink * delta

    ax.figure.canvas.draw()
    start_px, end_px = ax.transData.transform([start, end])
    length = np.linalg.norm(end_px - start_px)
    if length == 0:
        raise ValueError("The arrow endpoints must be different")

    direction = (end_px - start_px) / length
    normal = np.array([-direction[1], direction[0]])
    scale = ax.figure.dpi / 72

    head_length = min(headlength * scale, 0.8 * length)
    base_px = end_px - head_length * direction
    half_width = headwidth * scale / 2

    # Convert back to data coordinates so the endpoints remain attached.
    inverse = ax.transData.inverted()
    base = inverse.transform(base_px)
    corners = inverse.transform([
        base_px + half_width * normal,
        base_px - half_width * normal,
    ])

    shaft, = ax.plot(
        [start[0], base[0]], [start[1], base[1]],
        color=color, alpha=alpha, linewidth=width,
        linestyle='--', dash_capstyle='butt',
    )
    head = Polygon(
        [end, corners[0], corners[1]],
        facecolor=color, edgecolor='none', alpha=alpha,
    )
    ax.add_patch(head)
    return shaft, head


# construction scheme

φ = (1+np.sqrt(5.))/2.
Θ = np.atan(1/φ)

Φ = np.array([1,1/φ])/np.linalg.norm([1,1/φ])     # cut line slope unit vector
Ψ = np.array([-1/φ,1])/np.linalg.norm([-1/φ,1])   # unit vector perpendicular to cut line slope
nx = np.array([1,0])                              # x unit vector
ny = np.array([0,1])                              # y unit vector

N = 6
size = 80

FL_Right = fibonacci_lattice( fibonacci_word_T(N) )               # forward on cut line
FL_Left = -fibonacci_lattice( fibonacci_word_T(N)[::-1] )[::-1]   # backwards on cut line

FL = np.vstack([ FL_Left[:-1], FL_Right ])                        # concatenate, don't duplicate origin

fig, ax = plt.subplots(1,1, figsize=(10,10))

# red tile
ax.add_patch(
    matplotlib.patches.Rectangle(
        (0,1), np.sin(Θ), np.sin(Θ), angle=np.degrees(Θ)-180, fc='red', ec='red', alpha=0.1) )

# blue/red hatched tile
plt.rcParams["hatch.linewidth"] = 2
ax.add_patch(
    matplotlib.patches.Rectangle(
        [1,0]+Ψ*(np.cos(Θ)-np.sin(Θ)), np.sin(Θ), np.cos(Θ), angle=np.degrees(Θ)-270, 
        fc='blue', ec='red', hatch='+', alpha=0.1) )

# blue tile
ax.add_patch(
    matplotlib.patches.Rectangle(
        (1,0), np.cos(Θ)-np.sin(Θ), np.cos(Θ), angle=np.degrees(Θ)-270, fc='blue', ec='blue', alpha=0.1) )

# torus unit cell
ax.add_patch(
    matplotlib.patches.Rectangle(
        (0,0), 1, 1, lw=3, fc='none', ec='black', alpha=1) )

# cut line
X = np.array([-0.1,1.1]) 
ax.plot(X, X/φ, 'k', dashes=(15,5,1,5), lw=0.75)

ax.plot([-np.tan(Θ)*np.cos(Θ)**2,1], [1-np.sin(Θ)**2, 1-np.sin(Θ)**2], 'k', dashes=(1,5), lw=1)
ax.plot([-np.tan(Θ)*np.sin(Θ)**2,1], [np.sin(Θ)**2, np.sin(Θ)**2], 'k', dashes=(1,5), lw=1)

# internal arc boundaries
X = np.array([0,1])

ax.plot( *zip([1,1],[1,1]-(np.sin(Θ)+np.cos(Θ))*Φ), 'k', dashes=(15,15), lw=0.75)
ax.plot( *zip([1,0]+Ψ*(np.cos(Θ)-np.sin(Θ)),
                 [1,0]+Ψ*(np.cos(Θ)-np.sin(Θ)) -(Φ*np.cos(Θ))), 'k', dashes=(15,15), lw=0.75)

# external arc boundaries
X = np.array([-np.cos(Θ)*np.sin(Θ),0]) ; ax.plot(X, 1+X/φ, 'k', dashes=(15,15), lw=0.5)
X = np.array([np.sin(Θ)*np.sin(Θ),1]) ; ax.plot(X, (X-1)/φ, 'k', dashes=(15,15), lw=0.5)

# lattice points
Z = np.array([S*np.cos(Θ)+R*np.sin(Θ) for R,S in FL])
X = Z * np.cos(Θ)
Y = Z * np.sin(Θ)

# colors
norm = matplotlib.colors.Normalize(vmin=np.min(Z), vmax=np.max(Z))
C = matplotlib.colormaps['nipy_spectral'](norm(Z))
#C = matplotlib.colormaps['terrain'](norm(Z))

# arc in torus unit cell
ax.scatter(np.mod(X,1),np.mod(Y,1), marker='o', s=size, c=C, ec='k', lw=.5, zorder=2)

# left replica
mask = (np.mod(X,1) > .5)
ax.scatter(np.mod(X[mask],1)-1,np.mod(Y[mask],1), marker='o', s=size, c=C[mask], ec='k', lw=.5, zorder=2)

# lower replica
mask = (np.mod(X,1) < .5) & (Y != 0)
ax.scatter(np.mod(X[mask],1),np.mod(Y[mask],1)-1, marker='o', s=size, c=C[mask], ec='k', lw=.5, zorder=2)

# legend
ax.text(0.5, 1.05, '1', va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'k', 'size': 28})
ax.text(1.05, 0.5, '1', va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'k', 'size': 28})
ax.text(-0.1, 0.8, '$a^2$', va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'red', 'size': 28})
ax.text(0.4, -0.2, '$b^2$', va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'blue', 'size': 28})
ax.text(-0.20-0.1, 0.33, '$b$', va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'blue', 'size': 28})
ax.text(0.14-0.1, -0.23, '$a$', va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'red', 'size': 28})

ax.set_xlim(-0.5,1.05) ; ax.set_ylim(-0.5,1.1)
ax.set_axis_off()
ax.set_aspect(1)

ax.annotate(
    '', xytext= np.array([0,0]), xy=(Φ*np.cos(Θ)),
    arrowprops=dict(facecolor='blue', ec='none', alpha=.6, width=5, headwidth=15, headlength=20, shrink=0.04) )

# ax.annotate(
#     '', xytext=(Φ*np.cos(Θ)), xy=(Φ*np.cos(Θ))-nx,
#     arrowprops=dict(facecolor='blue', ec='none', alpha=.3, arrowstyle='->', linestyle='--', width=5, headwidth=15, headlength=20, shrink=0.04) )
dashed_arrow(ax, start=(Φ * np.cos(Θ)), end=(Φ * np.cos(Θ) - nx),shrink=0.04)

ax.annotate(
    '', xytext=np.cos(Θ)*Φ-nx, xy=(Φ*np.cos(Θ)-nx)+(Φ*np.sin(Θ)),
    arrowprops=dict(facecolor='red', ec='none', alpha=.6, width=5, headwidth=15, headlength=20, shrink=0.04) )

# ax.annotate(
#     '', xytext=(Φ*np.cos(Θ)-nx)+(Φ*np.sin(Θ)), xy=(Φ*np.cos(Θ)-nx)+(Φ*np.sin(Θ))-ny,
#     arrowprops=dict(facecolor='red', ec='none', alpha=.3, width=5, headwidth=15, headlength=20, shrink=0.04) )
dashed_arrow(ax, start=(Φ*np.cos(Θ)-nx)+(Φ*np.sin(Θ)), end=(Φ*np.cos(Θ)-nx)+(Φ*np.sin(Θ)-ny), color='red')

# little coordinate system (lower left): HS directions z_1, z_2 and PS direction x (along the cut line)
# keep it inside the extent of the tiles, so that the cropped size of the panel does not change
O = np.array([-0.385,-0.385])     # origin
l = 0.2                           # arrow length
# cut line underneath the x arrow, sticking out on both sides
ax.plot( *zip(O-0.06*Φ, O+(l+0.1)*Φ), 'k', dashes=(15,5,1,5), lw=0.75, zorder=1)
ax.text(*(O+(l+0.135)*Φ), r'$\mathrm{\mathbb{L}}$', va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'k', 'size': 24})
for vec, label, offset, lw in [
        (nx, '$z_1$', 0.045*nx, 1.5),
        (ny, '$z_2$', 0.04*ny, 1.5),
        (Φ,  '$x$',   -0.04*Φ+0.04*Ψ, 3)]:
    ax.annotate(
        '', xytext=O, xy=O+l*vec,
        arrowprops=dict(arrowstyle='-|>,head_length=0.7,head_width=0.25', color='k', lw=lw, mutation_scale=16,
                        shrinkA=0, shrinkB=0, joinstyle='miter') )
    ax.text(*(O+l*vec+offset), label, va='center', ha='center', fontdict={'family': 'sans-serif', 'color': 'k', 'size': 24})
    
fig.tight_layout()
fig.savefig('Fig1c.pdf')
