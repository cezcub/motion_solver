"""
Rigid body representation for multi-body dynamics simulation.

This module defines the RigidBody class that encapsulates mass properties
and provides methods for coordinate transformations and dynamics calculations.
"""

import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

from .transformations import transform_inertia_tensor, transform_vector


@dataclass
class RigidBody:
    """
    Rigid body with mass, center of gravity, and inertia tensor properties.
    
    All properties are defined in the body's local coordinate frame.
    Mass is in kg, distances in m, inertia in kg⋅m².
    """
    name: str = "Unnamed"
    mass: float = 1.0
    cg_local: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia_local: np.ndarray = field(default_factory=lambda: np.eye(3))
    
    def __post_init__(self):
        """Validate inputs after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """
        Validate mass properties for physical consistency.
        
        Raises:
            ValueError: If properties are invalid
        """
        # Check positive mass
        if self.mass <= 0:
            raise ValueError(f"Mass must be positive, got {self.mass}")
        
        # Check CG vector dimensions
        self.cg_local = np.array(self.cg_local)
        if self.cg_local.shape != (3,):
            raise ValueError("CG must be 3-element vector")
        
        # Check inertia tensor dimensions and properties
        self.inertia_local = np.array(self.inertia_local)
        if self.inertia_local.shape != (3, 3):
            raise ValueError("Inertia tensor must be 3x3 matrix")
        
        # Check symmetry
        if not np.allclose(self.inertia_local, self.inertia_local.T, rtol=1e-10):
            raise ValueError("Inertia tensor must be symmetric")
        
        # Check positive definiteness
        eigenvalues = np.linalg.eigvals(self.inertia_local)
        if np.any(eigenvalues <= 0):
            raise ValueError("Inertia tensor must be positive definite")
        
        # Check triangle inequality for principal moments
        I_sorted = np.sort(eigenvalues)
        if I_sorted[0] + I_sorted[1] <= I_sorted[2]:
            raise ValueError("Principal moments of inertia violate triangle inequality")
    
    def transform_inertia_to_global(self, R_local_to_global: np.ndarray) -> np.ndarray:
        """
        Transform inertia tensor from local to global frame.
        
        Args:
            R_local_to_global: 3x3 rotation matrix from local to global frame
            
        Returns:
            3x3 inertia tensor in global frame
        """
        return transform_inertia_tensor(self.inertia_local, R_local_to_global)
    
    def transform_cg_to_global(
        self,
        R_local_to_global: np.ndarray,
        origin_global: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Transform center of gravity to global frame.
        
        Args:
            R_local_to_global: 3x3 rotation matrix from local to global frame
            origin_global: Global position of local frame origin (optional)
            
        Returns:
            Center of gravity position in global frame
        """
        cg_global = transform_vector(R_local_to_global, self.cg_local)
        
        if origin_global is not None:
            origin_global = np.array(origin_global)
            if origin_global.shape != (3,):
                raise ValueError("Origin must be 3-element vector")
            cg_global += origin_global
            
        return cg_global
    
    def calculate_inertia_about_point(
        self,
        point_local: np.ndarray,
        R_local_to_global: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Calculate inertia tensor about an arbitrary point using parallel axis theorem.
        
        I_point = I_cg + m * [d × [d ×]]
        where d is vector from point to center of gravity.
        
        Args:
            point_local: Point about which to calculate inertia (in local frame)
            R_local_to_global: Optional rotation to global frame
            
        Returns:
            3x3 inertia tensor about the specified point
        """
        point_local = np.array(point_local)
        if point_local.shape != (3,):
            raise ValueError("Point must be 3-element vector")
        
        # Vector from point to center of gravity
        d = self.cg_local - point_local
        
        # Create skew-symmetric matrix for cross product
        d_skew = np.array([
            [0,     -d[2],  d[1]],
            [d[2],   0,    -d[0]],
            [-d[1],  d[0],  0   ]
        ])
        
        # Parallel axis theorem: I_point = I_cg + m * [d × [d ×]]
        # [d × [d ×]] = -d_skew²
        I_point = self.inertia_local + self.mass * (-d_skew @ d_skew)
        
        # Transform to global frame if requested
        if R_local_to_global is not None:
            I_point = transform_inertia_tensor(I_point, R_local_to_global)
            
        return I_point
    
    def calculate_kinetic_energy(
        self,
        velocity_cg: np.ndarray,
        angular_velocity: np.ndarray,
        R_local_to_global: Optional[np.ndarray] = None
    ) -> float:
        """
        Calculate total kinetic energy of the rigid body.
        
        T = (1/2) * m * v_cg² + (1/2) * ω^T * I * ω
        
        Args:
            velocity_cg: Linear velocity of center of gravity [m/s]
            angular_velocity: Angular velocity vector [rad/s]
            R_local_to_global: Optional rotation matrix for frame transformation
            
        Returns:
            Kinetic energy in Joules
        """
        velocity_cg = np.array(velocity_cg)
        angular_velocity = np.array(angular_velocity)
        
        if velocity_cg.shape != (3,):
            raise ValueError("Velocity must be 3-element vector")
        if angular_velocity.shape != (3,):
            raise ValueError("Angular velocity must be 3-element vector")
        
        # Translational kinetic energy
        T_trans = 0.5 * self.mass * np.dot(velocity_cg, velocity_cg)
        
        # Rotational kinetic energy
        I = self.inertia_local
        if R_local_to_global is not None:
            I = self.transform_inertia_to_global(R_local_to_global)
            
        T_rot = 0.5 * np.dot(angular_velocity, I @ angular_velocity)
        
        return T_trans + T_rot
    
    def calculate_angular_momentum(
        self,
        angular_velocity: np.ndarray,
        R_local_to_global: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Calculate angular momentum about center of gravity.
        
        L = I * ω
        
        Args:
            angular_velocity: Angular velocity vector [rad/s]
            R_local_to_global: Optional rotation matrix for frame transformation
            
        Returns:
            Angular momentum vector [kg⋅m²/s]
        """
        angular_velocity = np.array(angular_velocity)
        if angular_velocity.shape != (3,):
            raise ValueError("Angular velocity must be 3-element vector")
        
        I = self.inertia_local
        if R_local_to_global is not None:
            I = self.transform_inertia_to_global(R_local_to_global)
            
        return I @ angular_velocity
    
    def principal_axes_and_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate principal moments of inertia and principal axes.
        
        Returns:
            Tuple of (principal_moments, principal_axes_matrix)
            where principal_moments are sorted in ascending order
            and principal_axes_matrix columns are corresponding eigenvectors
        """
        eigenvalues, eigenvectors = np.linalg.eigh(self.inertia_local)
        
        # Sort by eigenvalues (principal moments)
        sort_indices = np.argsort(eigenvalues)
        principal_moments = eigenvalues[sort_indices]
        principal_axes = eigenvectors[:, sort_indices]
        
        # Ensure right-handed coordinate system
        if np.linalg.det(principal_axes) < 0:
            principal_axes[:, -1] *= -1
            
        return principal_moments, principal_axes
    
    def is_axially_symmetric(self, tolerance: float = 1e-6) -> bool:
        """
        Check if body is axially symmetric (two principal moments equal).
        
        Args:
            tolerance: Numerical tolerance for comparison
            
        Returns:
            True if axially symmetric
        """
        principal_moments, _ = self.principal_axes_and_moments()
        
        # Check for pairs of equal moments
        return (np.abs(principal_moments[0] - principal_moments[1]) < tolerance or
                np.abs(principal_moments[1] - principal_moments[2]) < tolerance)
    
    def is_spherically_symmetric(self, tolerance: float = 1e-6) -> bool:
        """
        Check if body is spherically symmetric (all principal moments equal).
        
        Args:
            tolerance: Numerical tolerance for comparison
            
        Returns:
            True if spherically symmetric
        """
        principal_moments, _ = self.principal_axes_and_moments()
        
        return (np.abs(principal_moments[0] - principal_moments[1]) < tolerance and
                np.abs(principal_moments[1] - principal_moments[2]) < tolerance)
    
    def copy(self) -> 'RigidBody':
        """Create a deep copy of the rigid body."""
        return RigidBody(
            name=self.name,
            mass=self.mass,
            cg_local=self.cg_local.copy(),
            inertia_local=self.inertia_local.copy()
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "name": self.name,
            "mass": self.mass,
            "cg_local": self.cg_local.tolist(),
            "inertia_local": self.inertia_local.tolist()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RigidBody':
        """Create RigidBody from dictionary representation."""
        return cls(
            name=data.get("name", "Unnamed"),
            mass=data["mass"],
            cg_local=np.array(data["cg_local"]),
            inertia_local=np.array(data["inertia_local"])
        )
    
    def __str__(self) -> str:
        """String representation of rigid body."""
        principal_moments, _ = self.principal_axes_and_moments()
        
        return (
            f"RigidBody(name='{self.name}', mass={self.mass:.3f} kg)\n"
            f"  CG: [{self.cg_local[0]:.3f}, {self.cg_local[1]:.3f}, {self.cg_local[2]:.3f}] m\n"
            f"  Principal moments: [{principal_moments[0]:.3f}, {principal_moments[1]:.3f}, "
            f"{principal_moments[2]:.3f}] kg⋅m²"
        )


# NOT YET USED: Intended to create a set of standard rigid body shapes (point mass, box, cylinder, etc.) for unit testing and benchmarking; not yet called in the test suite
def create_standard_bodies() -> Dict[str, RigidBody]:
    """
    Create dictionary of standard rigid body shapes for testing.
    
    Returns:
        Dictionary of standard rigid bodies
    """
    bodies = {}
    
    # Point mass
    bodies["point"] = RigidBody(
        name="Point Mass",
        mass=1.0,
        cg_local=np.zeros(3),
        inertia_local=np.zeros((3, 3))
    )
    
    # Solid sphere (radius=1m, mass=1kg)
    I_sphere = (2/5) * 1.0 * 1.0**2  # (2/5) * m * r²
    bodies["sphere"] = RigidBody(
        name="Solid Sphere",
        mass=1.0,
        cg_local=np.zeros(3),
        inertia_local=np.diag([I_sphere, I_sphere, I_sphere])
    )
    
    # Solid cylinder (radius=1m, height=2m, mass=1kg, z-axis)
    r, h, m = 1.0, 2.0, 1.0
    I_xx = I_yy = m * (3*r**2 + h**2) / 12  # About x,y axes
    I_zz = m * r**2 / 2  # About z axis
    bodies["cylinder"] = RigidBody(
        name="Solid Cylinder",
        mass=m,
        cg_local=np.zeros(3),
        inertia_local=np.diag([I_xx, I_yy, I_zz])
    )
    
    # Rectangular box (2x1x0.5m, mass=1kg)
    a, b, c, m = 2.0, 1.0, 0.5, 1.0
    I_xx = m * (b**2 + c**2) / 12
    I_yy = m * (a**2 + c**2) / 12
    I_zz = m * (a**2 + b**2) / 12
    bodies["box"] = RigidBody(
        name="Rectangular Box",
        mass=m,
        cg_local=np.zeros(3),
        inertia_local=np.diag([I_xx, I_yy, I_zz])
    )
    
    return bodies