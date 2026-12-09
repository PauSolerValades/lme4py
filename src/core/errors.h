// errors.h — lme4python (not in lme4): R's error classes for the ported core (DESIGN E11).
//
// lme4 2.1-0's C++ signals errors three ways: `throw std::invalid_argument` and
// `throw std::runtime_error` (kept as is in this port, site by site), and one
// `Rcpp::stop` (an Rcpp::exception: a std::exception, NOT a std::runtime_error).
// R code the core calls back into (Matrix's CHOLMOD error handler's Rf_error, an
// error in a family closure or in nlmer's model) raises an R error, which longjmps
// past every C++ catch. Only std::runtime_error is retryable: external.cpp's
// profilePhi catches exactly `std::runtime_error&`. So the two fatal kinds get
// their own types here; the C API's guard() maps both to LME4_ERR_RUNTIME.
#ifndef LME4_ERRORS_H
#define LME4_ERRORS_H

#include <exception>
#include <string>

namespace lme4 {
    /** upstream Rcpp::stop(msg) */
    class RcppStopped : public std::exception {
        std::string d_msg;
    public:
        explicit RcppStopped(const std::string& msg) : d_msg(msg) {}
        const char *what() const noexcept override {return d_msg.c_str();}
    };

    /** an R-level error where upstream evaluates R code (R: Rf_error / longjmp) */
    class RError : public std::exception {
        std::string d_msg;
    public:
        explicit RError(const std::string& msg) : d_msg(msg) {}
        const char *what() const noexcept override {return d_msg.c_str();}
    };
}

#endif /* LME4_ERRORS_H */
