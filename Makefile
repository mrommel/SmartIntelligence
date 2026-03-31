# define the name of the virtual environment directory
VENV := .venv

# default target, when make executed without arguments
all: venv

$(VENV)/bin/activate: requirements.txt
	./$(VENV)/bin/python3.13 -m venv $(VENV)
	./$(VENV)/bin/pip3.13 install --upgrade pip
	./$(VENV)/bin/pip3.13 install --no-cache-dir -r requirements.txt

# venv is a shortcut target
venv: $(VENV)/bin/activate

run: venv
	echo "Creating virtual environment with Python 3.13"
	./$(VENV)/bin/python3.13 manage.py runserver 8097

make_migrations: venv
	./$(VENV)/bin/python3.13 manage.py makemigrations
	./$(VENV)/bin/python3.13 manage.py sqlmigrate intelligence 0005  # change this
	./$(VENV)/bin/python3.13 manage.py migrate

migrate: venv
	./$(VENV)/bin/python3.13 manage.py migrate

create_superuser: venv
	./$(VENV)/bin/python3.13 manage.py createsuperuser
# mrommel + c5Aws5L5LKIeRJs3

# create_app: venv
#	./$(VENV)/bin/python3.13 manage.py startapp intelligence

tests: venv
	./$(VENV)/bin/python3.13 manage.py test
