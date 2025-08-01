module pytorch_test

!  use shr_kind_mod, only: r8 => shr_kind_r8

  use ftorch, only : torch_model, torch_model_load, torch_model_forward, &
          torch_tensor, torch_tensor_from_array, torch_kCPU, torch_delete

  ! Import precision info from iso
  use, intrinsic :: iso_fortran_env, only : sp => real64

  implicit none
  save

  ! Set working precision for reals
  integer, parameter :: wp = sp

  character(len=256) :: cb_torch_model = "/global/homes/a/agett/python/ftorch/constant_model.pt"
  type(torch_model) :: model_pytorch

  public init_neural_net, neural_net

contains

  subroutine init_neural_net()
    implicit none
    call torch_model_load(model_pytorch, trim(cb_torch_model),torch_kCPU)
  end subroutine init_neural_net

  subroutine neural_net()
     implicit none
     integer              :: in_layout(1) = [1]
     integer              :: out_layout(1) = [1]

     ! NN variables
     type(torch_tensor), dimension(1) :: in_tensor, out_tensor
     
     real(wp) :: in_data(2) = [1.0_wp, 2.0_wp]
     real(wp), dimension(2) :: out_data

     call torch_model_load(model_pytorch, trim(cb_torch_model),torch_kCPU)

     call torch_tensor_from_array(out_tensor(1), out_data, out_layout, torch_kCPU)
     call torch_tensor_from_array(in_tensor(1), in_data, in_layout, torch_kCPU) 

     call torch_model_forward(model_pytorch, in_tensor, out_tensor)

  end subroutine neural_net

end module pytorch_test