#!/usr/bin/env python3
"""
Script để tạo admin user đầu tiên
Chạy: python create_admin.py
"""

from models import User

def create_admin():
    print("="*60)
    print("TẠO ADMIN USER ĐẦU TIÊN")
    print("="*60)
    
    # Khởi tạo bảng users nếu chưa có
    User.init_users_table()
    
    # Nhập thông tin admin
    username = input("\nNhập username admin: ").strip()
    if not username:
        print(" Username không được để trống!")
        return
    
    email = input("Nhập email admin: ").strip()
    if not email:
        email = f"{username}@attendance.local"
        print(f" Sử dụng email mặc định: {email}")
    
    password = input("Nhập password admin: ").strip()
    if len(password) < 6:
        print(" Password phải có ít nhất 6 ký tự!")
        return
    
    confirm_password = input("Nhập lại password: ").strip()
    if password != confirm_password:
        print(" Password không khớp!")
        return
    
    # Tạo admin user
    user_id = User.create_user(username, email, password, role='admin')
    
    if user_id:
        print("\n Tạo admin thành công!")
        print(f"User ID: {user_id}")
        print(f"Username: {username}")
        print(f"Email: {email}")
        print(f"Role: admin")
        print("\nBạn có thể đăng nhập ngay bây giờ!")
    else:
        print("\n Lỗi: Username hoặc email đã tồn tại!")

if __name__ == "__main__":
    create_admin()
