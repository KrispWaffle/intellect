/* -ffp-contract=off defines no macro. */
#if defined(_MSC_VER)
#if !defined(_M_FP_STRICT)
#error "the AOT kernel must be compiled with /fp:strict"
#endif
#elif !defined(__OPTIMIZE__) || defined(__FAST_MATH__) || !defined(__NO_MATH_ERRNO__)
#error "the AOT kernel must be compiled with -O2 -fno-fast-math -ffp-contract=off -fno-math-errno"
#endif
