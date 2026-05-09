#!/usr/bin/env python3
"""
Script setup để khởi tạo hệ thống
Tạo admin mặc định: admin / admin123
"""

import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import User

def setup():
    print("="*60)
    print(" SETUP ATTENDANCE SYSTEM")
    print("="*60)
    
    # Khởi tạo bảng users
    print("\n Khởi tạo database...")
    User.init_users_table()
    print(" Database đã sẵn sàng")
    
    # Kiểm tra xem đã có admin chưa
    admin = User.find_by_username('admin')
    if admin:
        print("\n  Admin user đã tồn tại!")
        print(f"   Username: admin")
        print(f"   Role: {admin['role']}")
    else:
        # Tạo admin mặc định
        print("\n Tạo admin user mặc định...")
        user_id = User.create_user(
            username='admin',
            email='admin@attendance.local',
            password='admin123',
            role='admin'
        )
        
        if user_id:
            print(" Đã tạo admin user:")
            print(f"   Username: admin")
            print(f"   Password: admin123")
            print(f"   Role: admin")
        else:
            print(" Lỗi khi tạo admin user")
    
    print("\n" + "="*60)
    print(" SETUP HOÀN TẤT!")
    print("="*60)
    print("\n Hướng dẫn sử dụng:")
    print("1. Chạy server: python app.py")
    print("2. Truy cập: http://localhost:5000")
    print("3. Đăng nhập: admin / admin123")
    print("4. Thêm sinh viên và thu thập khuôn mặt")
    print("5. Train model (trong Dashboard)")
    print("6. Điểm danh bằng camera")
    print("="*60)

if __name__ == "__main__":
    setup()
