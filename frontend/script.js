const carInput=document.getElementById("name");
const carDropdown=document.getElementById("carDropdown");
const form=document.getElementById("predictionForm");
const loading=document.getElementById("loading");
const result=document.getElementById("result");
const predictedPrice=document.getElementById("predictedPrice");
const errorBox=document.getElementById("error");
const warningBox=document.getElementById("warning");
const resetButton=document.getElementById("resetButton");

let cars=[];
let selectedCar="";

async function loadCars(){
    try{
        const response=await fetch("/cars");
        if(!response.ok){
            throw new Error("Could not load car names.");
        }
        cars=await response.json();
    }catch(error){
        showError(error.message);
    }
}

function highlightMatch(car,searchText){
    const index=car.toLowerCase().indexOf(searchText.toLowerCase());

    if(index===-1){
        return document.createTextNode(car);
    }

    const fragment=document.createDocumentFragment();

    const before=car.substring(0,index);
    const match=car.substring(index,index+searchText.length);
    const after=car.substring(index+searchText.length);

    fragment.appendChild(
        document.createTextNode(before)
    );

    const strong=document.createElement("strong");
    strong.textContent=match;
    fragment.appendChild(strong);

    fragment.appendChild(
        document.createTextNode(after)
    );

    return fragment;
}

function showCarDropdown(searchText){
    carDropdown.innerHTML="";

    if(searchText.length===0){
        carDropdown.style.display="none";
        return;
    }

    const matches=cars
        .filter(car=>car.toLowerCase().includes(searchText))
        .slice(0,15);

    if(matches.length===0){
        const noResults=document.createElement("div");
        noResults.className="no-results";
        noResults.textContent="No cars found";
        carDropdown.appendChild(noResults);
        carDropdown.style.display="block";
        return;
    }

    matches.forEach(car=>{
        const option=document.createElement("div");
        option.className="car-option";

        const icon=document.createElement("span");
        icon.className="car-icon";
        icon.textContent="🚗";

        const name=document.createElement("span");
        name.className="car-name";
        name.appendChild(
            highlightMatch(car,searchText)
        );

        option.appendChild(icon);
        option.appendChild(name);

        option.addEventListener("mousedown",function(event){
            event.preventDefault();

            carInput.value=car;
            selectedCar=car;

            carDropdown.innerHTML="";
            carDropdown.style.display="none";
        });

        carDropdown.appendChild(option);
    });

    carDropdown.style.display="block";
}

carInput.addEventListener("input",function(){
    const searchText=carInput.value.trim().toLowerCase();

    selectedCar="";

    showCarDropdown(searchText);
});

carInput.addEventListener("focus",function(){
    const searchText=carInput.value.trim().toLowerCase();

    if(searchText.length>0){
        showCarDropdown(searchText);
    }
});

document.addEventListener("click",function(event){
    if(!event.target.closest(".car-search-container")){
        carDropdown.style.display="none";
    }
});

form.addEventListener("submit",async function(event){
    event.preventDefault();

    if(!selectedCar||!cars.includes(carInput.value)){
        showError("Please select a car from the dropdown.");
        return;
    }

    result.classList.add("hidden");
    errorBox.classList.add("hidden");
    warningBox.classList.add("hidden");
    loading.classList.remove("hidden");

    const data={
        name:selectedCar,
        year:document.getElementById("year").value,
        km_driven:document.getElementById("km_driven").value,
        fuel:document.getElementById("fuel").value,
        seller_type:document.getElementById("seller_type").value,
        transmission:document.getElementById("transmission").value,
        owner:document.getElementById("owner").value
    };

    try{
        const response=await fetch("/predict",{
            method:"POST",
            headers:{
                "Content-Type":"application/json"
            },
            body:JSON.stringify(data)
        });

        const responseData=await response.json();

        if(!response.ok){
            throw new Error(
                responseData.error||"Prediction failed."
            );
        }

        const price=Number(
            responseData.predicted_price
        );

        predictedPrice.textContent=
            formatIndianCurrency(price);

        result.classList.remove("hidden");

        if(responseData.warning){
            showWarning(responseData.warning);
        }

    }catch(error){
        showError(error.message);
    }finally{
        loading.classList.add("hidden");
    }
});

resetButton.addEventListener("click",function(){
    form.reset();

    selectedCar="";

    carDropdown.innerHTML="";
    carDropdown.style.display="none";

    result.classList.add("hidden");
    errorBox.classList.add("hidden");
    warningBox.classList.add("hidden");
    loading.classList.add("hidden");
});

function formatIndianCurrency(value){
    return new Intl.NumberFormat("en-IN",{
        style:"currency",
        currency:"INR",
        maximumFractionDigits:0
    }).format(value);
}

function showError(message){
    errorBox.textContent=message;
    errorBox.classList.remove("hidden");
}

function showWarning(message){
    warningBox.textContent=message;
    warningBox.classList.remove("hidden");
}

loadCars();