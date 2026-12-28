# reference Fib14c figure 2.ipynb
# use ~/Local/Anaconda3/bin/python3

from fractions import Fraction

import numpy as np

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from scipy.interpolate import griddata
from scipy.signal import convolve2d

DPI = 600   # resolution of the rasterized potential maps (as in the notebook PNGs)

#
#  1. rational approximants of the golden ratio
#

#  list of successive rational approximants p/q to phi via continued fraction expansion,
#  stopping after max_iters or when |p/q - phi| <= tol

def continued_fraction_convergents(phi, max_iters=30, tol=1e-12):
    x = float(phi)
    p2, p1 = 0, 1
    q2, q1 = 1, 0

    L = []
    for _ in range(max_iters):
        p = int(np.floor(x)) * p1 + p2
        q = int(np.floor(x)) * q1 + q2
        L.append(Fraction(p,q))
        if abs(p/q - phi) <= tol:
            # acceptable error reached
            break
        if abs(x - np.floor(x)) < 1e-15:
            # exact rational reached
            break
        x = 1/(x - np.floor(x))
        p2, p1 = p1, p
        q2, q1 = q1, q
    else:
        print(f'Warning: max_iters={max_iters} reached without convergence to tol={tol}')

    return L

# test
phi = (1+np.sqrt(5))/2
for q in continued_fraction_convergents(phi=phi):
    print(f'{str(q):20} =  {float(q)}')
print(f'{float(q)-phi}')


#
#  2. Generate arc/cutline 1D quasi crystal
#

# calculate arc positions xs and segment lengths a,b for a 1D arc/cutline quasicrystal of iterations length
# where φ is the cutline slope (golden ratio by default)

def QC_gen_ab_arc(iterations=1, φ=(1+np.sqrt(5))/2):
    Θ = np.arctan(1/φ)                               # cut line slope angle
    (a, b) = (np.sin(Θ), np.cos(Θ))                  # R(red, short length a), S(blue, long length b) segments along the cut line
    x = 0
    xs = [x]
    for n in range(iterations):
        x = x-a if x>a-b else x+b
        xs.append(x)
    return a, b, np.array(xs)

# digit sequence for cut-line positions for a 1D arc/cutline quasicrystal defined by a,b,xs returned by QC_gen_ab_arc
# digits are 0 for a short segment (R) and 1 for a long segment (S)

def QC_gen_digits(a,b,xs):
    return np.array([ 0 if x>a-b else 1 for x in xs])

# cumulative segment indices for lattice points along the cut-line
# for a 1D arc/cutline quasicrystal defined by a,b,xs returned by QC_gen_ab_arc

def QC_gen_segments(a,b,xs):
    na, nb = 0, 0
    L = [(na,nb)]
    for x in xs:
        (na, nb) = (na, nb+1) if x>a-b else (na+1, nb)
        L.append((na,nb))
    return np.array(L)

# 1D quasicrystal lattice positions zs on the cutline defined by a,b,xs returned by QC_gen_ab_arc

def QC_gen_lattice(a,b,xs):
    z = 0
    zs = [z]
    for x in xs:
        z += b if x>a-b else a
        zs.append(z)
    return np.array(zs)


#
#  3. potential on the torus unit cell
#

# blur along the -tau direction using a wrapped 1D Gaussian convolution kernel

def directional_gaussian_kernel(direction, sigma_pixels, truncate=4.0):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    radius = int(np.ceil(truncate * sigma_pixels))
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=float)
    center = radius
    offsets = np.arange(-radius, radius + 1, dtype=float)
    weights = np.exp(-0.5 * (offsets / sigma_pixels) ** 2)

    for offset, weight in zip(offsets, weights):
        row = center + offset * direction[0]
        col = center + offset * direction[1]
        row0 = int(np.floor(row))
        col0 = int(np.floor(col))
        drow = row - row0
        dcol = col - col0

        for row_index, row_weight in ((row0, 1 - drow), (row0 + 1, drow)):
            if not (0 <= row_index < kernel.shape[0]):
                continue
            for col_index, col_weight in ((col0, 1 - dcol), (col0 + 1, dcol)):
                if 0 <= col_index < kernel.shape[1]:
                    kernel[row_index, col_index] += weight * row_weight * col_weight

    return kernel / kernel.sum()

# potential along the cut line from all (replicated) lattice points Znp
# V = 1 - sum_n 1/(1+|Z-Zn|/σ), evaluated in chunks of Z to limit memory
# (same summation order as the full meshgrid version in the notebook)

def cutline_potential(Z, Znp, σ=1.2, chunk=2000):
    V = np.empty_like(Z)
    for i in range(0, len(Z), chunk):
        Zs, Znps = np.meshgrid(Z[i:i+chunk], Znp)
        V[i:i+chunk] = 1 - np.sum( 1/(1+(np.abs(Zs-Znps)/σ)**1), axis=0)
    return V

# periodic approximant phi of the golden ratio: torus unit cell potential map
#   Z      : sampling points along the cut line
#   replicas : number of periodic replicas of the lattice on each side
#   y0s    : perpendicular offsets of parallel cut lines
#   blur   : blur the potential along the -tau direction

def QC_panel(phi, Z, replicas, y0s, blur=False):
    periode = phi.numerator + phi.denominator

    arc = QC_gen_ab_arc(periode-1, φ=float(phi))
    a, b, xs = arc

    periode_length = b*phi.numerator + a*phi.denominator
    print(f'phi={phi} ({float(phi)}), {periode=}, {periode_length=}')

    # print extended letters
    L = []
    for n,d in enumerate(QC_gen_digits(*QC_gen_ab_arc(3*periode-1, φ=float(phi)))):
        if n % periode==0:
            L.append('|')
        L.append('R' if d else 'S')
    print(''.join(L))

    # discrete lattice points along right-side semi-infinte cut line
    Zn = QC_gen_lattice(*arc)

    Znp = np.hstack( [Zn[:-1] + n*periode_length for n in np.arange(-replicas,replicas+1,1) ] )  # replicas
    V = cutline_potential(Z, Znp)

    # collect (x,y,z) data
    L = []
    for y0 in y0s:
        L.extend([((b*z1 + y0*a/b) % 1, (a*z1 - y0) % 1, v1) for z1,v1 in zip(Z,V)])

    x,y,z = zip(*L)

    # new regular grid
    xi = np.linspace(0,1,1001)
    yi = np.linspace(0,1,1001)
    Xi, Yi = np.meshgrid(xi, yi)

    # interpolate
    Zi = griddata((x, y), z, (Xi, Yi), method='nearest')

    if blur:
        tau = (1 + np.sqrt(5)) / 2
        sigma_blur_pixels = 10.0
        kernel = directional_gaussian_kernel(direction=(-tau, 1.0), sigma_pixels=sigma_blur_pixels)
        Zi = convolve2d(Zi, kernel, mode='same', boundary='wrap')

    return a, b, Zn, Xi, Yi, Zi

# density plot + arc + cut line in the torus unit cell

def plot_panel(a, b, Zn, Xi, Yi, Zi, colorbar=False):
    fig, ax = plt.subplots(1,1, figsize=(10,10))

    # density plot
    sp = ax.pcolormesh(Xi, Yi, Zi, shading='auto', cmap='terrain', vmin=np.min(Zi), vmax=np.max(Zi), rasterized=True)

    # color scale
    cb = None
    if colorbar:
        cb = fig.colorbar(sp, ax=ax, orientation='horizontal', location='top', fraction=0.05, pad=0.02)
        cb.set_ticks([])

    # QC lattice point colors
    norm = matplotlib.colors.Normalize(vmin=np.min(Zn), vmax=np.max(Zn))
    C = matplotlib.colormaps['grey'](norm(Zn))

    # arc
    ax.scatter( np.mod(Zn*b,1), np.mod(Zn*a,1), marker='.', s=700, c=C, ec='k', lw=.5, zorder=3)

    # cut line
    ax.plot([0,1],[0,a/b],'k',dashes=(15,3,1,3))

    ax.set_aspect(1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xticklabels([]); ax.set_yticklabels([])

    fig.tight_layout()
    return fig, cb


#
#  4. Fig 2(a): approximant 809/500, single cut line
#

panel_ab = dict(phi=Fraction(1618, 1000), Z=np.linspace(0, 201, 200001), replicas=5, y0s=[0])

fig, _ = plot_panel( *QC_panel(**panel_ab) )
fig.savefig('Fig2a.pdf', dpi=DPI)
plt.close(fig)


#
#  5. Fig 2(b): as (a), blurred along -tau; plus the shared color bar
#

data_b = QC_panel(**panel_ab, blur=True)

fig, _ = plot_panel( *data_b )
fig.savefig('Fig2b.pdf', dpi=DPI)
plt.close(fig)

# color bar: crop of panel (b) drawn with a colorbar on top,
# white margin of 24px (left), 18px (right), 39px (top) and 37px (bottom) at 600 dpi around the bar frame
fig, cb = plot_panel( *data_b, colorbar=True )
fig.canvas.draw()
bar = cb.ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
lw = cb.outline.get_linewidth()/72/2     # half frame line width (inch)
fig.savefig('Fig2_colorbar.pdf', dpi=DPI,
            bbox_inches=Bbox([[bar.x0 - lw - 24/600, bar.y0 - lw - 37/600], [bar.x1 + lw + 18/600, bar.y1 + lw + 39/600]]))
plt.close(fig)


#
#  6. Fig 2(c): approximant 5/3, band of parallel cut lines
#

phi = Fraction(5,3)
periode = phi.numerator + phi.denominator
a, b, _ = QC_gen_ab_arc(periode-1, φ=float(phi))
fig, _ = plot_panel( *QC_panel(phi, Z=np.linspace(0, b*phi.numerator + a*phi.denominator, periode * 1001), replicas=50,
                               y0s=((a+b)/periode*b) * np.linspace(-0.5, 0.5, 101, endpoint=False)) )
fig.savefig('Fig2c.pdf', dpi=DPI)
plt.close(fig)


#
#  7. Fig 2(d) -unused-: approximant 21/13, band of parallel cut lines
#

phi = Fraction(21,13)
periode = phi.numerator + phi.denominator
a, b, _ = QC_gen_ab_arc(periode-1, φ=float(phi))
fig, _ = plot_panel( *QC_panel(phi, Z=np.linspace(0, b*phi.numerator + a*phi.denominator, periode * 1001), replicas=50,
                               y0s=((a+b)/periode*b) * np.linspace(-0.5, 0.5, 101, endpoint=False)) )
fig.savefig('Fig2d.pdf', dpi=DPI)
plt.close(fig)
