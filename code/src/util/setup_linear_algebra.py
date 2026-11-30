from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='linear_algebra',
    ext_modules=[
        CppExtension(
            'linear_algebra',
            ['linear_algebra.cpp'],
            extra_compile_args={'cxx': ['-O3']} 
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)