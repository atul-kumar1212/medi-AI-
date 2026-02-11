from rest_framework import permissions

class IsDoctorOrReadOnly(permissions.BasePermission):
    """
    Custom permission to only allow doctors to edit medicines.
    """
    def has_permission(self, request, view):
        # Read permissions are allowed to any request
        if request.method in permissions.SAFE_METHODS:
            return True
        # Write permissions are only allowed to doctors
        return request.user and request.user.is_authenticated and request.user.user_type == 'doctor'