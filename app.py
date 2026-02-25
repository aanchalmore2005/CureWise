from flask import Flask, render_template

app = Flask(__name__)

# Home
@app.route('/')
def home():
    return render_template('index.html')

# About
@app.route('/about')
def about():
    return render_template('about.html')

# Services
@app.route('/service')
def service():
    return render_template('service.html')

# Department
@app.route('/department')
def department():
    return render_template('department.html')

@app.route('/department-single')
def department_single():
    return render_template('department-single.html')

# Doctor
@app.route('/doctor')
def doctor():
    return render_template('doctor.html')

@app.route('/doctor-single')
def doctor_single():
    return render_template('doctor-single.html')

# Appointment
@app.route('/appointment')
def appointment():
    return render_template('appoinment.html')  # keep spelling same as your file

# Blog
@app.route('/blog')
def blog():
    return render_template('blog-sidebar.html')

@app.route('/blog-single')
def blog_single():
    return render_template('blog-single.html')

# Contact
@app.route('/contact')
def contact():
    return render_template('contact.html')


if __name__ == '__main__':
    app.run(debug=True)