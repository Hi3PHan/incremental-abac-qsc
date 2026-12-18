package cfggpmining.research;
import cfggpmining.mining.*;
import cfggpmining.rebac.*;
import java.io.*;
import java.util.*;
import rebac.ReBACGrammarGenerator;

/** File/export hooks only; selection and evolution remain the author's code. */
public class ResearchFsBridge {
  public static void export(Config c) {
    String folder=System.getProperty("research.export");
    Set<String> permissions=new TreeSet<>();int wsc=0;
    try {
      try(PrintWriter out=new PrintWriter(folder+"/rules.txt")) {
        for(Rule r:c.getMinedRules()) {
          out.println(r);wsc+=r.getWSC();
          for(Triple<String,String,String> t:ReBACFitnessHelper.computeCoveredUP(r,c).getFirst())
            permissions.add(t.getFirst()+"\t"+t.getSecond()+"\t"+t.getThird());
        }
      }
      try(PrintWriter out=new PrintWriter(folder+"/permissions.tsv")){for(String p:permissions)out.println(p);}
      try(PrintWriter out=new PrintWriter(folder+"/author_wsc.json")){out.println("{\"author_wsc\":"+wsc+"}");}
    }catch(IOException e){throw new RuntimeException(e);}
  }
  public static void main(String[] args) throws Exception {
    if(args[0].equals("grammar")) {
      ReBACGrammarGenerator.generateReBACGrammar(args[1],args[2],args[3],args[4]);return;
    }
    TuningConfig tc=new TuningConfig();TuningConfig.readConfiguration(args[2],tc);
    PolicyMining pm=new PolicyMining();
    long start=System.nanoTime();
    pm.mineReBACPolicy(args[1],args[5],args[5],args[3],args[6]+"/native.output",args[6]+"/native.ac",
        "","",args[2],args[4],tc.getTuningParameters().get(0),args[7],"research_1_0");
    try(PrintWriter out=new PrintWriter(args[6]+"/timing.json")) {
      out.println("{\"evolution_process_seconds\":"+(System.nanoTime()-start)/1e9+"}");
    }
  }
}
