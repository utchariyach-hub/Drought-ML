FROM ubuntu:22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# อัปเดตและติดตั้ง Python + pip + cron
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    cron \
    && apt-get clean

# สร้างไดเรกทอรีสำหรับโปรเจกต์
WORKDIR /app

# คัดลอกไฟล์ทั้งหมดไปยัง container
COPY . .

# ติดตั้ง Python packages
RUN pip3 install --no-cache-dir -r requirements.txt

# สร้าง log file สำหรับ cron
RUN touch /app/logs/cron.log

# เปิด interactive shell เมื่อ container เริ่มทำงาน
CMD ["/bin/bash"]
