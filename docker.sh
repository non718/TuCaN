if docker ps -aq --format '{{.Names}}' | grep 'tucan-blue' > /dev/null; 
then
    echo "Starting Green"
    docker ps -aq --format '{{.Names}}' | grep 'tucan-blue' | xargs -r docker stop
    NAME=tucan-green
else
    echo "Starting Blue"
    docker ps -aq --format '{{.Names}}' | grep 'tucan-green' | xargs -r docker stop
    NAME=tucan-blue
fi

docker build -t $NAME-img . && \
docker run \
    $1 \
    -it --rm \
    -v $(pwd):/app \
    --gpus all \
    --name $NAME \
    --shm-size=256G \
    $NAME-img \
    /bin/bash
