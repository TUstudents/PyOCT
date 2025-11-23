# PyOCT Refactoring Analysis & Implementation Plan

## Executive Summary

PyOCT is a Python library for optical imaging reconstruction supporting:
1. **Spectral-Domain OCT (SD-OCT)** - Time-domain to frequency-domain transformation
2. **Digital Holography Microscopy (DHM)** - Off-axis holographic reconstruction
3. **Computational Adaptive Optics (CAO)** - Advanced aberration corrections

**Current Status**: Functional but architecturally monolithic with significant technical debt.

---

## 1. Theory & Achievements

### 1.1 Spectral-Domain OCT (PyOCTRecon.py)

**Theory Implemented**:
- **Spectral Resampling (Beta-correction)**: Transform from λ-space to k-space using sinc interpolation
- **Dispersion Correction (Alpha-correction)**: Computational correction via phase multiplication
- **Background Subtraction**: Two methods:
  - NoCAO: Static background from separate acquisition
  - CAO: Adaptive background estimation from median filtering in spatial domain
- **Fourier Transform**: DFT-based reconstruction to generate depth profiles

**Mathematical Pipeline**:
```
Raw Data → Background Subtraction → β-matrix (resampling) →
α-matrix (dispersion) → FFT → OCT Image
```

**Achievements**:
- ✅ Basic SD-OCT reconstruction working
- ✅ Camera dispersion correction with polynomial calibration
- ✅ Batch processing for large datasets
- ✅ Both real and complex data output

### 1.2 Digital Holography (HoloLib.py)

**Theory Implemented**:
- **Hilbert Transform**: Spatial frequency filtering for off-axis holography
- **Sideband Selection**: Automatic detection of interference frequency
- **Phase Unwrapping**: Using skimage.restoration.unwrap_phase
- **Background Correction**: Polynomial fitting (tilt, 2nd order)
- **Contrast Calculation**: AC/DC amplitude ratio

**Mathematical Pipeline**:
```
Raw Hologram → FFT → Sideband Isolation → iFFT →
Phase Unwrapping → Background Correction → Quantitative Phase
```

**Achievements**:
- ✅ CPU and GPU (PyTorch) implementations
- ✅ Batch processing with configurable chunk sizes
- ✅ Reference beam correction
- ✅ Automatic focus detection

### 1.3 Computational Adaptive Optics (CAO.py)

**Theory Implemented**:
- **Coherence Gate Curvature Removal**: 2D quadratic fitting in k-space
- **Phase Registration**: Coverglass-referenced stabilization
- **Bulk Demodulation**: FFT-based carrier frequency removal
- **Numerical Refocusing (Violent Defocus)**: Angular spectrum method

**Mathematical Pipeline**:
```
Volume Data → Coherence Gate Removal → Focal Plane Registration →
Phase Registration → Bulk Demodulation → Numerical Refocusing
```

**Achievements**:
- ✅ Automated coverglass detection
- ✅ Focal plane search algorithms (3 methods: 2D fit, max, percentile)
- ✅ Full CAO pipeline integration

---

## 2. Critical Gaps Analysis

### 2.1 Architecture Issues

#### Problem: God Objects
- `OCTImagingProcessing` class (574 lines) handles:
  - Configuration parsing (XML)
  - File I/O (binary, HDF5)
  - Data processing (resampling, FFT, dispersion)
  - Visualization (plotting)
  - Saving results

**Violation**: Single Responsibility Principle

#### Problem: No Abstraction Layers
```python
# Current: Direct implementation mixing
class OCTImagingProcessing:
    def __init__(self, ...30+ parameters...):
        # I/O logic
        # Processing logic
        # Visualization logic
```

**Missing**:
- Abstract base classes for reconstruction methods
- Interface segregation
- Strategy pattern for algorithms

#### Problem: Tight Coupling
- Processing steps hardcoded in sequence
- Cannot swap resampling algorithms without modifying core class
- GPU/CPU selection scattered across multiple files

### 2.2 Code Quality Issues

#### Naming Inconsistencies
```python
# Mixed conventions found:
OCTImagingProcessing()  # PascalCase class
bkgndSubtraction()      # camelCase method
find_sideband()         # snake_case function
```

#### Magic Numbers Everywhere
```python
# From CAO.py:
start_bias = 50  # What does this represent?
extend_num_pixels = 240  # Why 240?
pos_cover = Settings["RefGlassPos"]  # String keys everywhere
```

#### No Type Hints
```python
# Current
def Resample(self):
    N = self.Settings['NumCameraPix']
    # ...

# Should be:
def resample(self, num_pixels: int) -> np.ndarray:
```

#### Error Handling
```python
# Current: Bare try-except
try:
    output = ...
except:
    output = ...  # Swallows all errors!
```

### 2.3 Performance Issues

#### Memory Inefficiency
```python
# CAO.py line 409-413: Multiple full volume copies
inData = np.fft.fft(inData, axis=0)  # In-place possible?
for i in range(np.shape(inData)[0]):
    inData[i,:,:] = inData[i,:,:] * correction  # Line-by-line
```

#### Inconsistent GPU Usage
- HoloLib: GPU via PyTorch
- PyOCTRecon: CPU only
- No unified acceleration strategy

#### Redundant Computations
```python
# Computed multiple times in CAO.py:
k_m = Settings['k'] * 1e9  # Line 207
# ...
k_m = Settings['k'] * 1e9  # Line 268 (recomputed!)
```

### 2.4 Configuration Management

**Current State**:
```python
# Settings as unvalidated dictionary
Settings = {'NumCameraPix': 2048, 'alpha2': -50, ...}
# Access via string keys (error-prone)
val = Settings['NumCameraPix']  # Typo = runtime error
```

**Problems**:
- No validation
- No type safety
- No default values mechanism
- No versioning

### 2.5 Testing & Quality Assurance

**Current State**:
- ❌ No unit tests found
- ❌ No integration tests
- ❌ No CI/CD pipeline
- ❌ No code coverage metrics
- ❌ No performance benchmarks

**Risk**: Refactoring without tests is extremely dangerous.

### 2.6 Documentation Gaps

- Inconsistent docstrings
- No API reference
- No architecture documentation
- No tutorials for extensibility
- Math notation not clearly defined

---

## 3. Better Architecture Proposal

### 3.1 Layered Architecture

```
┌─────────────────────────────────────────────────┐
│         Application Layer (CLI/GUI)             │
├─────────────────────────────────────────────────┤
│         High-Level API (Pipelines)              │
│   - OCTPipeline, DHMPipeline, CAOPipeline       │
├─────────────────────────────────────────────────┤
│         Processing Layer (Algorithms)           │
│   - Resampling, Dispersion, FFT, etc.           │
├─────────────────────────────────────────────────┤
│         Core Abstractions (Interfaces)          │
│   - IReconstructor, ICorrector, IProcessor      │
├─────────────────────────────────────────────────┤
│         Infrastructure Layer                    │
│   - DataIO, Configuration, Logging              │
└─────────────────────────────────────────────────┘
```

### 3.2 Recommended Design Patterns

#### 3.2.1 Strategy Pattern for Algorithms
```python
from abc import ABC, abstractmethod

class ResamplingStrategy(ABC):
    @abstractmethod
    def resample(self, data: np.ndarray, k_vector: np.ndarray) -> np.ndarray:
        pass

class SincResampling(ResamplingStrategy):
    def resample(self, data, k_vector):
        # Current sinc implementation
        ...

class LinearResampling(ResamplingStrategy):
    def resample(self, data, k_vector):
        # Alternative method
        ...
```

#### 3.2.2 Pipeline Pattern for Processing
```python
class ProcessingPipeline:
    def __init__(self):
        self._steps: List[ProcessingStep] = []

    def add_step(self, step: ProcessingStep) -> 'ProcessingPipeline':
        self._steps.append(step)
        return self

    def execute(self, data: OCTData) -> OCTData:
        for step in self._steps:
            data = step.process(data)
        return data

# Usage:
pipeline = (ProcessingPipeline()
    .add_step(BackgroundSubtraction(method='cao'))
    .add_step(SpectralResampling(method='sinc'))
    .add_step(DispersionCorrection(alpha2=-50, alpha3=-12))
    .add_step(FourierTransform())
)
```

#### 3.2.3 Builder Pattern for Configuration
```python
class OCTConfig:
    def __init__(self):
        self.num_camera_pixels: int = 2048
        self.alpha2: float = -50.0
        # ... with validation

    @classmethod
    def from_xml(cls, path: str) -> 'OCTConfig':
        # Parse and validate
        ...

class OCTConfigBuilder:
    def with_camera_pixels(self, n: int) -> 'OCTConfigBuilder':
        self._config.num_camera_pixels = n
        return self

    def build(self) -> OCTConfig:
        return self._config
```

#### 3.2.4 Factory Pattern for Reconstructors
```python
class ReconstructorFactory:
    _registry = {}

    @classmethod
    def register(cls, name: str, reconstructor_class):
        cls._registry[name] = reconstructor_class

    @classmethod
    def create(cls, name: str, config: OCTConfig) -> IReconstructor:
        return cls._registry[name](config)

# Usage:
ReconstructorFactory.register('sd-oct', SDOCTReconstructor)
ReconstructorFactory.register('dhm', DHMReconstructor)

reconstructor = ReconstructorFactory.create('sd-oct', config)
```

### 3.3 Module Structure

```
pyoct/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── interfaces.py          # ABC definitions
│   ├── data_structures.py     # OCTData, DHMData classes
│   ├── exceptions.py          # Custom exceptions
│   └── types.py               # Type aliases
├── config/
│   ├── __init__.py
│   ├── oct_config.py
│   ├── dhm_config.py
│   └── validators.py
├── io/
│   ├── __init__.py
│   ├── readers.py             # Binary, HDF5, XML readers
│   ├── writers.py
│   └── parsers.py
├── processing/
│   ├── __init__.py
│   ├── resampling/
│   │   ├── sinc.py
│   │   └── linear.py
│   ├── dispersion/
│   │   ├── alpha_correction.py
│   │   └── beta_correction.py
│   ├── transforms/
│   │   ├── fourier.py
│   │   └── hilbert.py
│   └── cao/
│       ├── coherence_gate.py
│       ├── defocus.py
│       └── phase_registration.py
├── reconstruction/
│   ├── __init__.py
│   ├── oct_reconstructor.py
│   ├── dhm_reconstructor.py
│   └── pipeline.py
├── acceleration/
│   ├── __init__.py
│   ├── gpu_manager.py
│   └── backends/
│       ├── numpy_backend.py
│       ├── cupy_backend.py
│       └── torch_backend.py
├── utils/
│   ├── __init__.py
│   ├── pattern_matching.py
│   ├── filtering.py
│   └── math_utils.py
├── visualization/
│   ├── __init__.py
│   ├── oct_viewer.py
│   └── phase_viewer.py
└── cli/
    ├── __init__.py
    └── commands.py
```

---

## 4. Detailed Refactoring Plan

### Phase 1: Foundation (Weeks 1-2)

#### Step 1.1: Setup Testing Infrastructure
**Priority**: CRITICAL - Do this first!

**Tasks**:
1. Install pytest, pytest-cov, pytest-benchmark
2. Create test directory structure:
```
tests/
├── unit/
│   ├── test_resampling.py
│   ├── test_dispersion.py
│   └── ...
├── integration/
│   ├── test_oct_pipeline.py
│   └── ...
└── fixtures/
    └── sample_data.py
```
3. Write characterization tests for existing behavior
4. Setup CI pipeline (GitHub Actions)

**Deliverable**: Test coverage baseline established

#### Step 1.2: Extract Core Abstractions
**Goal**: Define interfaces without breaking existing code

**Tasks**:
```python
# core/interfaces.py
from abc import ABC, abstractmethod
from typing import Protocol

class IProcessor(Protocol):
    """Base interface for all processing steps"""
    def process(self, data: np.ndarray) -> np.ndarray:
        ...

class IReconstructor(ABC):
    """Base class for reconstruction algorithms"""
    @abstractmethod
    def reconstruct(self, raw_data: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def validate_input(self, data: np.ndarray) -> bool:
        pass

class ICorrector(ABC):
    """Base class for correction algorithms"""
    @abstractmethod
    def correct(self, data: np.ndarray, settings: dict) -> np.ndarray:
        pass
```

**Deliverable**: `core/interfaces.py` with full type hints

#### Step 1.3: Create Configuration System
**Goal**: Replace dictionary-based settings

**Tasks**:
```python
# config/oct_config.py
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

@dataclass
class OCTConfig:
    """Validated OCT configuration"""

    # Camera parameters
    num_camera_pixels: int = 2048
    camera_matrix: np.ndarray = field(default_factory=lambda: np.array([
        1.169980E3, 1.310930E-1, -3.823410E-6, -7.178150E-10
    ]))

    # Dispersion correction
    alpha2: float = -50.0
    alpha3: float = -12.0

    # Wavelength
    central_wavelength: float = 1300.0  # nm

    def __post_init__(self):
        self.validate()

    def validate(self):
        if self.num_camera_pixels <= 0:
            raise ValueError("num_camera_pixels must be positive")
        # ... more validation

    @classmethod
    def from_xml(cls, xml_path: str) -> 'OCTConfig':
        """Load configuration from XML settings file"""
        # Implementation...
        pass
```

**Deliverable**: Type-safe configuration classes

### Phase 2: Modularization (Weeks 3-5)

#### Step 2.1: Extract Processing Algorithms

**Task 1: Resampling Module**
```python
# processing/resampling/sinc.py
class SincResampler:
    """Sinc interpolation for k-space resampling"""

    def __init__(self, threshold: float = 1e-3):
        self.threshold = threshold

    def resample(
        self,
        data: np.ndarray,
        k_acquired: np.ndarray,
        num_points: int
    ) -> np.ndarray:
        """
        Resample spectral data to uniform k-space

        Args:
            data: Input spectral data [N_pixels, ...]
            k_acquired: Acquired k-vector [N_pixels]
            num_points: Number of output points

        Returns:
            Resampled data [num_points, ...]
        """
        # Extract current implementation from PyOCTRecon.Resample()
        # Add logging, validation, error handling
        ...
```

**Task 2: Dispersion Correction Module**
```python
# processing/dispersion/alpha_correction.py
class AlphaCorrector:
    """Computational dispersion correction"""

    def __init__(self, alpha2: float, alpha3: float, w0: float):
        self.alpha2 = alpha2
        self.alpha3 = alpha3
        self.w0 = w0
        self._correction_matrix = None

    @property
    def correction_matrix(self) -> np.ndarray:
        """Lazy computation of correction matrix"""
        if self._correction_matrix is None:
            self._correction_matrix = self._compute_matrix()
        return self._correction_matrix

    def _compute_matrix(self) -> np.ndarray:
        # Extract from AlphaMatrix()
        ...

    def correct(self, data: np.ndarray) -> np.ndarray:
        """Apply dispersion correction"""
        return self.correction_matrix @ data
```

**Task 3: Background Subtraction Module**
```python
# processing/background/cao.py
class CAOBackgroundEstimator:
    """Computational Adaptive Optics background estimation"""

    def estimate(
        self,
        data: np.ndarray,
        method: str = 'median'
    ) -> np.ndarray:
        """
        Estimate background from signal data

        Args:
            data: Complex OCT data [Z, X, Y]
            method: 'median', 'mean', or 'adaptive'

        Returns:
            Estimated background [Z, X, Y]
        """
        # Extract from CAO reconstruction logic
        ...
```

#### Step 2.2: Create Reconstruction Pipelines

```python
# reconstruction/oct_reconstructor.py
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

class SDOCTReconstructor:
    """Spectral-Domain OCT Reconstructor"""

    def __init__(
        self,
        config: OCTConfig,
        resampler: Optional[ResamplingStrategy] = None,
        corrector: Optional[ICorrector] = None
    ):
        self.config = config
        self.resampler = resampler or SincResampler()
        self.corrector = corrector or AlphaCorrector(
            config.alpha2, config.alpha3, config.wctr
        )

        self._pipeline = self._build_pipeline()

    def _build_pipeline(self) -> ProcessingPipeline:
        """Construct the processing pipeline"""
        pipeline = ProcessingPipeline()

        if self.config.background_method == 'cao':
            pipeline.add_step(CAOBackgroundStep())
        else:
            pipeline.add_step(StaticBackgroundStep())

        pipeline.add_step(ResamplingStep(self.resampler))
        pipeline.add_step(DispersionCorrectionStep(self.corrector))
        pipeline.add_step(FourierTransformStep())

        return pipeline

    def reconstruct(
        self,
        raw_data: np.ndarray,
        background: Optional[np.ndarray] = None
    ) -> OCTVolume:
        """
        Reconstruct OCT volume from raw spectral data

        Args:
            raw_data: Raw interferogram [Z, X, Y]
            background: Optional background data

        Returns:
            Reconstructed OCT volume with metadata
        """
        logger.info(f"Starting reconstruction: shape={raw_data.shape}")

        # Validate input
        self._validate_input(raw_data)

        # Execute pipeline
        oct_data = OCTData(raw_data, config=self.config)
        result = self._pipeline.execute(oct_data)

        logger.info("Reconstruction complete")
        return OCTVolume(result.data, metadata=result.metadata)

    def _validate_input(self, data: np.ndarray):
        """Validate input data shape and type"""
        if data.shape[0] != self.config.num_camera_pixels:
            raise ValueError(
                f"Expected {self.config.num_camera_pixels} pixels, "
                f"got {data.shape[0]}"
            )
```

#### Step 2.3: Implement Data Structures

```python
# core/data_structures.py
from dataclasses import dataclass
from typing import Optional, Dict, Any
import numpy as np

@dataclass
class OCTData:
    """Container for OCT data through processing pipeline"""

    data: np.ndarray
    config: OCTConfig
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    def copy(self) -> 'OCTData':
        """Create a deep copy"""
        return OCTData(
            data=self.data.copy(),
            config=self.config,
            metadata=self.metadata.copy()
        )

@dataclass
class OCTVolume:
    """Reconstructed OCT volume with rich metadata"""

    data: np.ndarray
    metadata: Dict[str, Any]

    # Physical dimensions
    x_pixel_size: Optional[float] = None  # μm
    y_pixel_size: Optional[float] = None  # μm
    z_pixel_size: Optional[float] = None  # μm

    # Processing history
    processing_steps: List[str] = field(default_factory=list)

    def intensity(self, gamma: float = 0.4) -> np.ndarray:
        """Get intensity with gamma correction"""
        return np.abs(self.data) ** gamma

    def cross_section(
        self,
        axis: str,
        index: int,
        gamma: float = 0.4
    ) -> np.ndarray:
        """Extract cross-section"""
        intensity = self.intensity(gamma)
        if axis == 'xz':
            return intensity[:, :, index]
        elif axis == 'yz':
            return intensity[:, index, :]
        else:
            raise ValueError(f"Unknown axis: {axis}")

    def save(self, path: str, format: str = 'hdf5'):
        """Save volume to file"""
        writer = WriterFactory.create(format)
        writer.write(path, self)
```

### Phase 3: GPU Acceleration Unification (Week 6)

#### Step 3.1: Abstract Backend System

```python
# acceleration/backends/base.py
from abc import ABC, abstractmethod

class ComputeBackend(ABC):
    """Abstract compute backend"""

    @abstractmethod
    def fft2(self, data: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def ifft2(self, data: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def to_device(self, data: np.ndarray) -> Any:
        pass

    @abstractmethod
    def to_host(self, data: Any) -> np.ndarray:
        pass

# acceleration/backends/numpy_backend.py
class NumpyBackend(ComputeBackend):
    """CPU backend using NumPy"""

    def fft2(self, data):
        return np.fft.fft2(data)

# acceleration/backends/torch_backend.py
class TorchBackend(ComputeBackend):
    """GPU backend using PyTorch"""

    def __init__(self, device: str = 'cuda:0'):
        self.device = torch.device(device)

    def fft2(self, data):
        tensor = torch.from_numpy(data).to(self.device)
        result = torch.fft.fft2(tensor)
        return result.cpu().numpy()

# acceleration/gpu_manager.py
class GPUManager:
    """Manages backend selection and GPU resources"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_backend(self, prefer_gpu: bool = True) -> ComputeBackend:
        """Get appropriate backend"""
        if prefer_gpu and torch.cuda.is_available():
            return TorchBackend()
        return NumpyBackend()
```

### Phase 4: I/O Refactoring (Week 7)

#### Step 4.1: Reader/Writer Abstractions

```python
# io/readers.py
class OCTReader(ABC):
    """Abstract OCT data reader"""

    @abstractmethod
    def read(self, path: str) -> OCTData:
        pass

class BinaryOCTReader(OCTReader):
    """Read raw binary OCT data"""

    def __init__(self, config: OCTConfig):
        self.config = config

    def read(
        self,
        path: str,
        start_frame: int = 0,
        num_frames: int = 1
    ) -> OCTData:
        """
        Read binary OCT data

        Args:
            path: Path to .bin file
            start_frame: Starting frame index
            num_frames: Number of frames to read

        Returns:
            OCTData object with raw data
        """
        with open(path, 'rb') as f:
            # Calculate offset
            offset = self._calculate_offset(start_frame)
            f.seek(offset)

            # Read data
            num_voxels = self._calculate_voxels(num_frames)
            raw_data = np.fromfile(f, dtype=np.uint16, count=num_voxels)

            # Reshape
            data = self._reshape_data(raw_data, num_frames)

            return OCTData(data, config=self.config)

    def _calculate_offset(self, start_frame: int) -> int:
        Z = self.config.num_camera_pixels
        X = self.config.num_ascans
        return start_frame * X * Z * np.dtype(np.uint16).itemsize

class HDF5OCTReader(OCTReader):
    """Read HDF5 OCT data"""

    def read(self, path: str) -> OCTData:
        import h5py

        with h5py.File(path, 'r') as f:
            if 'OCTData_real' in f:
                # Complex data
                real = f['OCTData_real'][()]
                imag = f['OCTData_imag'][()]
                data = real + 1j * imag
            else:
                data = f['OCTData'][()]

            # Read metadata
            metadata = self._read_metadata(f)

            # Reconstruct config
            config = self._reconstruct_config(metadata)

            return OCTData(data, config=config, metadata=metadata)
```

### Phase 5: Logging & Monitoring (Week 8)

```python
# utils/logging_config.py
import logging
import sys

def setup_logging(level: str = 'INFO', log_file: Optional[str] = None):
    """Setup application logging"""

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )

# Usage in reconstructor:
logger = logging.getLogger(__name__)

def reconstruct(self, data):
    logger.info(f"Starting reconstruction: {data.shape}")
    logger.debug(f"Config: alpha2={self.config.alpha2}")

    with ProgressLogger("Resampling", total=data.shape[0]) as progress:
        for i in range(data.shape[0]):
            # Process
            progress.update(1)
```

### Phase 6: Visualization Separation (Week 9)

```python
# visualization/oct_viewer.py
class OCTViewer:
    """Interactive OCT volume viewer"""

    def __init__(self, volume: OCTVolume):
        self.volume = volume

    def show_cross_section(
        self,
        axis: str = 'xz',
        index: int = 0,
        gamma: float = 0.4,
        show_depth_profile: bool = True
    ):
        """Show cross-section with depth profile"""
        fig, axes = self._create_figure_layout(show_depth_profile)

        # Main image
        cs = self.volume.cross_section(axis, index, gamma)
        im = axes['main'].imshow(cs, cmap='hot')

        if show_depth_profile:
            profile = np.mean(np.abs(self.volume.data), axis=(1, 2))
            axes['profile'].plot(profile)

        return fig, axes
```

### Phase 7: CLI & API (Week 10)

```python
# cli/commands.py
import click
from pyoct import OCTConfigBuilder, SDOCTReconstructor, BinaryOCTReader

@click.group()
def cli():
    """PyOCT Command Line Interface"""
    pass

@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), required=True)
@click.option('--config', '-c', type=click.Path(exists=True))
@click.option('--alpha2', type=float, default=-50.0)
@click.option('--alpha3', type=float, default=-12.0)
@click.option('--gpu/--no-gpu', default=True)
def reconstruct_oct(input_file, output, config, alpha2, alpha3, gpu):
    """Reconstruct SD-OCT data"""

    # Load configuration
    if config:
        oct_config = OCTConfig.from_xml(config)
    else:
        oct_config = (OCTConfigBuilder()
            .with_alpha2(alpha2)
            .with_alpha3(alpha3)
            .build())

    # Read data
    reader = BinaryOCTReader(oct_config)
    data = reader.read(input_file)

    # Reconstruct
    reconstructor = SDOCTReconstructor(oct_config, use_gpu=gpu)
    volume = reconstructor.reconstruct(data.data)

    # Save
    volume.save(output)

    click.echo(f"Reconstruction complete: {output}")

if __name__ == '__main__':
    cli()
```

---

## 5. Migration Strategy

### 5.1 Backward Compatibility

**Strategy**: Adapter Pattern

```python
# Legacy wrapper
class OCTImagingProcessing:
    """Legacy interface - delegates to new architecture"""

    def __init__(self, root_dir, sampleID, bkgndID, **kwargs):
        # Map old parameters to new config
        self._config = self._convert_legacy_params(kwargs)

        # Create new reconstructor
        self._reconstructor = SDOCTReconstructor(self._config)

        # Run reconstruction
        reader = BinaryOCTReader(self._config)
        data = reader.read(f"{root_dir}/{sampleID}_raw.bin")
        self._result = self._reconstructor.reconstruct(data.data)

    @property
    def OCTData(self):
        """Legacy property access"""
        return self._result.intensity()

    def ShowXZ(self, *args, **kwargs):
        """Legacy visualization method"""
        viewer = OCTViewer(self._result)
        return viewer.show_cross_section(*args, **kwargs)
```

### 5.2 Incremental Rollout

1. **Phase 1**: New code alongside old (adapters)
2. **Phase 2**: Deprecation warnings in old code
3. **Phase 3**: Remove old code after 2 version cycles

```python
# Example deprecation
import warnings

def OCTImagingProcessing(*args, **kwargs):
    warnings.warn(
        "OCTImagingProcessing is deprecated. "
        "Use SDOCTReconstructor instead. "
        "See migration guide: https://...",
        DeprecationWarning,
        stacklevel=2
    )
    return _LegacyOCTAdapter(*args, **kwargs)
```

---

## 6. Testing Strategy

### 6.1 Unit Tests

```python
# tests/unit/test_resampling.py
import pytest
import numpy as np
from pyoct.processing.resampling import SincResampler

class TestSincResampler:
    @pytest.fixture
    def resampler(self):
        return SincResampler()

    @pytest.fixture
    def test_data(self):
        """Generate synthetic spectral data"""
        k = np.linspace(1e6, 2e6, 2048)  # Non-uniform k-space
        signal = np.sin(2 * np.pi * 1e5 * k)
        return signal, k

    def test_output_shape(self, resampler, test_data):
        signal, k = test_data
        result = resampler.resample(signal, k, num_points=2048)
        assert result.shape == (2048,)

    def test_energy_conservation(self, resampler, test_data):
        """Energy should be approximately conserved"""
        signal, k = test_data
        result = resampler.resample(signal, k, num_points=2048)

        energy_in = np.sum(np.abs(signal)**2)
        energy_out = np.sum(np.abs(result)**2)

        np.testing.assert_allclose(
            energy_out / energy_in,
            1.0,
            rtol=0.1  # 10% tolerance
        )

    def test_sinc_interpolation_property(self, resampler):
        """Sinc should reproduce band-limited signals"""
        # Test with known band-limited signal
        ...
```

### 6.2 Integration Tests

```python
# tests/integration/test_oct_pipeline.py
import pytest
from pyoct import SDOCTReconstructor, OCTConfig
from tests.fixtures import load_sample_data

class TestSDOCTPipeline:
    @pytest.fixture
    def config(self):
        return OCTConfig(
            num_camera_pixels=2048,
            alpha2=-50.0,
            alpha3=-12.0
        )

    def test_full_reconstruction_pipeline(self, config):
        """End-to-end reconstruction test"""
        # Load sample data
        raw_data = load_sample_data('sample_oct.bin')

        # Reconstruct
        reconstructor = SDOCTReconstructor(config)
        volume = reconstructor.reconstruct(raw_data)

        # Assertions
        assert volume.shape == (1024, 120, 128)
        assert volume.dtype == np.complex128
        assert not np.any(np.isnan(volume.data))

    def test_cao_vs_nocao_consistency(self, config):
        """Compare CAO and NoCAO methods"""
        raw_data = load_sample_data('sample_oct.bin')
        background = load_sample_data('background.bin')

        # NoCAO
        config.background_method = 'static'
        reconstructor_nocao = SDOCTReconstructor(config)
        result_nocao = reconstructor_nocao.reconstruct(
            raw_data,
            background=background
        )

        # CAO
        config.background_method = 'cao'
        reconstructor_cao = SDOCTReconstructor(config)
        result_cao = reconstructor_cao.reconstruct(raw_data)

        # Should be different but correlated
        correlation = np.corrcoef(
            result_nocao.intensity().flatten(),
            result_cao.intensity().flatten()
        )[0, 1]

        assert correlation > 0.8  # Strong correlation expected
```

### 6.3 Performance Tests

```python
# tests/performance/test_benchmarks.py
import pytest
from pyoct import SDOCTReconstructor
from tests.fixtures import load_sample_data

@pytest.mark.benchmark
class TestPerformance:
    def test_reconstruction_speed(self, benchmark):
        """Benchmark reconstruction speed"""
        data = load_sample_data('sample_oct.bin')
        config = OCTConfig()
        reconstructor = SDOCTReconstructor(config)

        result = benchmark(reconstructor.reconstruct, data)

        # Assert performance targets
        assert benchmark.stats.mean < 5.0  # < 5 seconds

    @pytest.mark.parametrize('backend', ['numpy', 'torch'])
    def test_backend_comparison(self, backend, benchmark):
        """Compare CPU vs GPU performance"""
        ...
```

---

## 7. Documentation Plan

### 7.1 API Documentation

Use Sphinx with NumPy-style docstrings:

```python
def resample(
    self,
    data: np.ndarray,
    k_acquired: np.ndarray,
    num_points: int
) -> np.ndarray:
    """
    Resample spectral data to uniform k-space using sinc interpolation.

    This method performs band-limited interpolation to transform non-uniformly
    sampled spectral data into uniformly spaced k-space, which is required for
    accurate Fourier-domain OCT reconstruction.

    Parameters
    ----------
    data : ndarray, shape (N, ...)
        Input spectral data where first dimension is spectral samples
    k_acquired : ndarray, shape (N,)
        Non-uniform k-vector corresponding to acquired data
    num_points : int
        Number of uniform k-space points in output

    Returns
    -------
    resampled : ndarray, shape (num_points, ...)
        Resampled data on uniform k-grid

    Notes
    -----
    The sinc interpolation kernel is:

    .. math:: K(x) = \\mathrm{sinc}\\left(\\frac{x - x_i}{\\Delta x}\\right)

    where :math:`\\Delta x` is the non-uniform spacing.

    References
    ----------
    .. [1] Wojtkowski et al., "Ultrahigh-resolution, high-speed, Fourier
       domain optical coherence tomography and methods for dispersion
       compensation", Optics Express (2004)

    Examples
    --------
    >>> resampler = SincResampler()
    >>> data = np.random.randn(2048)
    >>> k = np.linspace(1e6, 2e6, 2048)
    >>> result = resampler.resample(data, k, 2048)
    """
    ...
```

### 7.2 User Guide Structure

```
docs/
├── index.rst
├── getting_started/
│   ├── installation.rst
│   ├── quickstart.rst
│   └── basic_concepts.rst
├── user_guide/
│   ├── oct_reconstruction.rst
│   ├── dhm_reconstruction.rst
│   ├── cao_processing.rst
│   └── configuration.rst
├── api_reference/
│   ├── core.rst
│   ├── processing.rst
│   ├── reconstruction.rst
│   └── io.rst
├── developer_guide/
│   ├── architecture.rst
│   ├── contributing.rst
│   ├── extending.rst
│   └── testing.rst
└── examples/
    ├── basic_oct.rst
    ├── batch_processing.rst
    └── custom_pipeline.rst
```

### 7.3 Example Gallery

```python
# examples/basic_oct_reconstruction.py
"""
Basic SD-OCT Reconstruction
===========================

This example demonstrates basic spectral-domain OCT reconstruction
from raw binary data.
"""

from pyoct import SDOCTReconstructor, OCTConfig, BinaryOCTReader

# Create configuration
config = OCTConfig(
    num_camera_pixels=2048,
    alpha2=-50.0,
    alpha3=-12.0,
    central_wavelength=1300.0
)

# Read data
reader = BinaryOCTReader(config)
data = reader.read('path/to/data.bin', num_frames=10)

# Reconstruct
reconstructor = SDOCTReconstructor(config)
volume = reconstructor.reconstruct(data.data)

# Visualize
from pyoct.visualization import OCTViewer
viewer = OCTViewer(volume)
viewer.show_cross_section(axis='xz', index=64)
```

---

## 8. Success Metrics

### 8.1 Code Quality Metrics

| Metric | Current | Target |
|--------|---------|--------|
| Test Coverage | 0% | >80% |
| Type Hint Coverage | 0% | 100% |
| Cyclomatic Complexity (avg) | ~15 | <10 |
| Lines per Function (avg) | ~50 | <30 |
| Public API Functions | ~20 | ~50 |
| Documentation Coverage | ~30% | 100% |

### 8.2 Performance Metrics

| Operation | Current | Target |
|-----------|---------|--------|
| OCT Reconstruction (2048x512x128) | ~10s (CPU) | <5s (CPU), <1s (GPU) |
| DHM Reconstruction (2048x2048x100) | ~30s | <10s (GPU) |
| Memory Usage (peak) | ~8GB | <4GB |
| Startup Time | ~2s | <0.5s |

### 8.3 Usability Metrics

- API learning curve: <30 min for basic usage
- Full documentation coverage
- At least 10 working examples
- Clear error messages with suggestions

---

## 9. Risk Mitigation

### 9.1 Risks

| Risk | Impact | Probability | Mitigation |
|------|--------|-------------|------------|
| Breaking changes affect users | High | Medium | Maintain backward compatibility, deprecation warnings |
| Performance regression | Medium | Low | Benchmark suite, CI performance tests |
| Incomplete test coverage | High | Medium | Write tests first, enforce coverage thresholds |
| GPU dependencies issues | Medium | Medium | Graceful CPU fallback, clear error messages |

### 9.2 Rollback Plan

- Keep old code in `legacy/` branch
- Tag releases: v3.x (new), v2.x (legacy maintenance)
- Maintain parallel docs for 2 versions

---

## 10. Timeline Summary

| Phase | Duration | Key Deliverables |
|-------|----------|------------------|
| 1. Foundation | 2 weeks | Tests, interfaces, config system |
| 2. Modularization | 3 weeks | Extracted modules, pipelines |
| 3. GPU Unification | 1 week | Backend abstraction |
| 4. I/O Refactoring | 1 week | Reader/writer system |
| 5. Logging | 1 week | Logging infrastructure |
| 6. Visualization | 1 week | Separated viewers |
| 7. CLI/API | 1 week | Command-line interface |
| 8. Documentation | 2 weeks | Full docs, examples |
| **Total** | **12 weeks** | Refactored PyOCT v4.0 |

---

## 11. Next Immediate Actions

### Week 1 Priorities:

1. ✅ **Create this analysis document** (DONE)
2. **Setup test infrastructure**:
   - Install pytest, pytest-cov
   - Create test directory structure
   - Write first characterization test
3. **Define core interfaces**:
   - Create `core/interfaces.py`
   - Define `IReconstructor`, `IProcessor`, `ICorrector`
4. **Start configuration system**:
   - Create `OCTConfig` dataclass
   - Write validators
   - Add XML parser

### Commands to run:

```bash
# Setup development environment
pip install pytest pytest-cov pytest-benchmark black mypy

# Create directory structure
mkdir -p pyoct/{core,config,io,processing,reconstruction,utils}
mkdir -p tests/{unit,integration,fixtures}

# Initialize git flow
git checkout -b refactor/phase1-foundation

# Start with tests
pytest --cov=pyoct tests/
```

---

## Appendix A: References

### Key Papers

1. Wojtkowski et al., "Ultrahigh-resolution, high-speed, Fourier domain OCT"
2. Fercher et al., "Optical coherence tomography—principles and applications"
3. Goodman, J. W., "Introduction to Fourier Optics" (for DHM theory)

### Design Pattern Resources

- "Design Patterns: Elements of Reusable Object-Oriented Software" (Gang of Four)
- "Clean Architecture" by Robert C. Martin
- "Refactoring: Improving the Design of Existing Code" by Martin Fowler

---

## Appendix B: Glossary

- **SD-OCT**: Spectral-Domain Optical Coherence Tomography
- **DHM**: Digital Holography Microscopy
- **CAO**: Computational Adaptive Optics
- **QPI**: Quantitative Phase Imaging
- **Sinc interpolation**: Band-limited interpolation using sinc function
- **Alpha correction**: Computational dispersion correction
- **Beta correction**: Camera-based spectral resampling

---

**Document Version**: 1.0
**Date**: 2025-01-XX
**Author**: Refactoring Analysis for PyOCT
