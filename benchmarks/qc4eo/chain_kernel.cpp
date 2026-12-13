// Exact overlaps of H|0> states followed by diagonal Z and nearest-neighbour ZZ phases.
#include <cmath>
#include <complex>
extern "C" void fidelity(const double* x, const double* y, int nx, int ny, int d,
                         double scale, double coupling, double* out) {
    using z = std::complex<double>;
    for (int i=0; i<nx; ++i) for (int j=0; j<ny; ++j) {
        const double* a=x+i*d; const double* b=y+j*d;
        if (coupling == 0.0) {
            double k=1.0;
            for (int t=0; t<d; ++t) { double c=std::cos(scale*(a[t]-b[t])); k*=c*c; }
            out[i*ny+j]=k;
        } else {
            double angle=scale*(a[0]-b[0]);
            z plus=0.5*z(std::cos(angle),std::sin(angle));
            z minus=std::conj(plus);
            for (int t=1; t<d; ++t) {
                double field=scale*(a[t]-b[t]);
                double bond=scale*coupling*(a[t-1]*a[t]-b[t-1]*b[t]);
                z efield(std::cos(field),std::sin(field));
                z ebond(std::cos(bond),std::sin(bond));
                z next_plus=0.5*efield*(plus*ebond+minus*std::conj(ebond));
                z next_minus=0.5*std::conj(efield)*(plus*std::conj(ebond)+minus*ebond);
                plus=next_plus; minus=next_minus;
            }
            out[i*ny+j]=std::norm(plus+minus);
        }
    }
}
