let RELATION = function(){
	let self = this;
	self.sort = [...arguments];
	self.arite = self.sort.length;
	self.table = [];
	
	self.len = function(){
		return self.table.length;
	};
	
	self.d = function(){
		//Pour changer le nom des sortes. (Utile avant une jointure).
		let sort = arguments;
		let resu = new RELATION(...sort);
		resu.table = self.table.map((T) => [...T]);
		return resu;
	};
	
	self.rmdup = function(){
		let set = {};
		let tabl = [];
		for(let t of self.table){
			if (!(t in set)){
				set[t] = true;
				tabl.push(t);
			}
		}
		self.table = tabl;
		return self;
	};
	
	self.add = function(){
		self.table.push(...arguments);
		return self;
	};
	
	self.p = function(){
		let sort = [...arguments];
		let resu = new RELATION(...sort);
		let indices = sort.map( (s) => self.sort.indexOf(s));
		let table = {};
		self.table.map(function(T){
			let t = indices.map((i) => T[i]);
			table[t] = t;
		});
		for (let t in table)
		{
			resu.table.push(table[t]);
		};
		return resu;
	};
	
	self.s = function(f){
		let resu = new RELATION(...(self.sort));
		let table = self.table.filter((x) => f(x));
		table = table.map((T) => [...T]);
		resu.table = table;
		return resu;
	};
	return self;
};

let union2 = function(rel1, rel2){
	let resu = new RELATION(...rel1.sort);
	resu.table = rel1.table.map((T) => [...T]);
	let table2 = rel2.table.map((T) => [...T]);
	resu.table.push(...table2);
	return resu.rmdup();
};

let union = function(){
	if(arguments.length == 0)
		return null;
	if(arguments.length == 1)
		return arguments[0]
	if (arguments.length == 2)
		return union2(...arguments)
	let u2 = union2(arguments[0], arguments[1]);
	let args = arguments.slice(2);
		return union(u2, ...args);
}

let diff = function(rel1, rel2){
	let ens = {};
	for(T in rel1){ // On dirait qu’il y a une erreux ici : Ne faut-il pas plutôt for(let T of rel1.table) ?
		ens[T] = [...T];
	}
	for(T in rel2){  // Même remarque.
		ens[T] = false;
	}
	let resu = new RELATION(...rel1.sort);
	for(let [T, vf] of Object.entries(ens)){
		if(vf)
		{
			resu.table.push(vf);
		}
	}
	return resu;
};

let join2 = function(rel1, rel2){
	let sort2 = rel2.sort;
	let sort_ = sort2.filter((s) => rel1.sort.indexOf(s) < 0);   // colonnes dans Rel2\Rel1
	let sort_i = sort2.filter((s) => rel1.sort.indexOf(s) >= 0); // colonnes dans Rel2 inter Rel1
	let sort = [...rel1.sort, ...sort_]; // d’abord les colonnes de rel1, suivies des colonnes de rel2\rel1.
	let resu = new RELATION(...sort);
	if(sort_i.length == 0)
	{
		// S’il n’y a aucune colonnes dans l’intersection, il s’agit d’un produit cartésien
		for(let t of rel1.table)
		{
			rel2.table.map((v) => resu.table.push([...t,...v]));
		}
		return resu;
	}
	// Sinon (si on a une intersection non vide entre les colonnes)
	let idxexter = sort2.map((x,i) => [x,i]).filter((x) => rel1.sort.indexOf(x[0]) < 0).map((x) => x[1]); // indice dans rel2 des colonnes de rel2\rel1
	let idxinter = sort2.map((x,i) => [x,i]).filter((x) => rel1.sort.indexOf(x[0]) >= 0).map((x) => x[1]);// indice dans rel2 des colonnes de rel2 inter rel1.
	let idxinter1 = sort_i.map((s) => rel1.sort.indexOf(s)); // indice dans rel1 des colonnes de rel2 inter rel1.
	
	let dic2 = {};
	for(let t of rel2.table){
		let clef = idxinter.map((i) => t[i]);
		if(clef in dic2){
			dic2[clef].push(idxexter.map((i) => t[i]));
		}
		else{
			dic2[clef] = [idxexter.map((i) => t[i])];
		}
	}
	for(let t of rel1.table){
		let clef = idxinter1.map((i) => t[i]);
		if(clef in dic2)
		{
			dic2[clef].map((v) => resu.table.push([...t,...v]));
		}
	}
	return resu;
};

let join = function(){
	if(arguments.length == 0)
		return null;
	if(arguments.length == 1)
		return arguments[0]
	if (arguments.length == 2)
		return join2(...arguments)
	let argus = [...arguments];
	let j2 = join2(argus[0], argus[1]);
	let args = argus.slice(2);
		return join(j2, ...args);
}

let test2 = function(){
	let rel_mg = new RELATION("mot", "groupe");      // mots dans une phrase
	let rel_sg = new RELATION("sommet", "groupe");   // sommets dans un AMR
	let arcs = new RELATION("sommet_s", "sommet_c", "rel"); // arcs entre les sommets de l’AMR
	arcs.add(["s1", "s3", "A0"], ["s1", "s5", "A1"], ["s1", "s2", "LOC"], ["s3", "s5", "pipo"]); //Construction d’un mini AMR
	
	rel_mg.add(["m1", "g1"], ["m2", "g1"], ["m3", "g3"], ["m5", "g5"]); // Le groupe g1 regroupe les mots m1 et m2. Les mots m3 et m5 ont leur propre groupe
	rel_sg.add(["s1", "g1"], ["s2", "g1"], ["s3", "g3"], ["s5", "g5"]); // Le groupe g1 regroupe les sommets s1 et s2. Les sommets s3 et s5 ont leur propre groupe.
	let rel_gg = join(rel_sg.d("sommet_s", "groupe_s"), arcs, rel_sg.d("sommet_c", "groupe_c")).p("groupe_s", "groupe_c", "rel");
	// La ligne précédente fait :
	// la jointure "sommet_S -- groupe_S -- sommet_C -- rel" entre les tables sommets groupe et relations,
	// la jointure entre cette table jointe et encore une fois la table sommet groupe pour obtenir la table ""sommet_S -- groupe_S -- sommet_C -- groupe_C -- rel"
	// puis fait la projection pour ne garder que les colonnes "groupe_S", "groupe_C" et "rel".
	rel_gg = rel_gg.s((x) => x[0] != x[1]);
	
};