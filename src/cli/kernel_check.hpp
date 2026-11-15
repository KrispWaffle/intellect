#ifndef INTELLECT_KERNEL_CHECK_HPP
#define INTELLECT_KERNEL_CHECK_HPP

// Either header has read <memory>; this file must read nothing the user's file did not.
#if defined(Tensor_HPP) || defined(INTELLECT_KERNEL_ENTRY_HPP)
::std::shared_ptr<::Tensor> intellect_kernel();
#else
struct intellect_kernel_requires_intellect_hpp;
intellect_kernel_requires_intellect_hpp intellect_kernel();
#endif

#endif
